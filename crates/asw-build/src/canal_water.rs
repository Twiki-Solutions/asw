//! Download and extract canal water polygons from Geofabrik PBF files.

use anyhow::{Context, Result};
use asw_core::passages::Passage;
use geo::{Area, Coord, LineString, Polygon};
use rayon::prelude::*;
use std::path::Path;
use std::process::Command;
use tracing::info;

use crate::shapefile::{polygon_intersects_bbox, Bbox};

/// OSM `water=` tag values kept as canal water. Other values (ponds, basins,
/// etc.) are excluded to avoid pulling in thousands of irrelevant water
/// bodies from the regional PBF; see `MIN_UNTAGGED_KM2` for water without one.
const WATER_TYPES: &[&str] = &[
    "lock",
    "reservoir",
    "lake",
    "river",
    "canal",
    "harbour",
    "estuary",
    "lagoon",
];

/// Water without a `water=` tag is kept from this size up: a stretch of the
/// St Lawrence and the channel into Mombasa have none.
const MIN_UNTAGGED_KM2: f64 = 1.0;

/// Does the polygon belong in the graph, by its `water=` tag ("" for none)?
fn is_passage_water(tag: &str, poly: &Polygon<f64>) -> bool {
    WATER_TYPES.contains(&tag) || (tag.is_empty() && area_km2(poly) >= MIN_UNTAGGED_KM2)
}

fn area_km2(poly: &Polygon<f64>) -> f64 {
    const KM_PER_DEG: f64 = 111.2;
    let lat = poly.exterior().0.first().map_or(0.0, |c| c.y);
    poly.unsigned_area() * KM_PER_DEG * KM_PER_DEG * lat.to_radians().cos()
}

/// Extract canal water polygons for all passages that have a `geofabrik_url`.
pub fn extract_canal_water(
    passages: &[Passage],
    build_bbox: Option<Bbox>,
    work_dir: &Path,
) -> Result<Vec<Polygon<f64>>> {
    let canal_dir = work_dir.join("canal-water");
    std::fs::create_dir_all(&canal_dir)?;

    // The passages of one extract are read together: a large extract takes
    // over a minute to parse.
    let mut extracts: Vec<(&str, Vec<&Passage>)> = Vec::new();

    for passage in passages {
        let url = match passage.geofabrik_url {
            Some(url) => url,
            None => continue,
        };

        // Skip if passage corridor doesn't overlap build bbox
        if let Some(bb) = build_bbox {
            if !passage.corridor.intersects(&bb) {
                info!("Skipping canal '{}' — outside build bbox", passage.name);
                continue;
            }
        }

        match extracts.iter_mut().find(|(u, _)| *u == url) {
            Some((_, group)) => group.push(passage),
            None => extracts.push((url, vec![passage])),
        }
    }

    // osmium is only needed when a passage in the build region has an extract
    if !extracts.is_empty() {
        let osmium_check = Command::new("osmium").arg("--version").output();
        if osmium_check.is_err() || !osmium_check.unwrap().status.success() {
            anyhow::bail!(
                "osmium-tool is required for canal water extraction. \
                 Install: apt install osmium-tool (Linux) or brew install osmium-tool (macOS)"
            );
        }
    }

    let mut all_water = Vec::new();
    for (url, group) in extracts {
        let names: Vec<&str> = group.iter().map(|p| p.name).collect();
        let names = names.join("', '");
        info!("Processing canal water for '{}'...", names);
        let corridors: Vec<Bbox> = group.iter().map(|p| p.corridor).collect();
        let water = extract_water(url, &corridors, &canal_dir)?;
        info!("  {} water polygons for '{}'", water.len(), names);
        all_water.extend(water);
    }

    if !all_water.is_empty() {
        info!("Total canal water polygons: {}", all_water.len());
    }

    Ok(all_water)
}

/// Water polygons of one extract that touch any of the corridors.
fn extract_water(url: &str, corridors: &[Bbox], work_dir: &Path) -> Result<Vec<Polygon<f64>>> {
    let file_name = url.rsplit('/').next().unwrap_or(url);
    let pbf_path = work_dir.join(file_name);
    let water_pbf_path = work_dir.join(format!("water-{file_name}"));
    let geojson_path = work_dir.join(format!("water-{file_name}.geojsonseq"));

    // Step 1: Download PBF (with caching)
    if !pbf_path.exists() {
        info!("  Downloading {}...", url);
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .timeout(std::time::Duration::from_secs(600))
            .build()?;
        let mut resp = client
            .get(url)
            .send()?
            .error_for_status()
            .context("Failed to download PBF")?;
        let tmp_path = pbf_path.with_extension("pbf.tmp");
        let mut file = std::fs::File::create(&tmp_path)?;
        let result = std::io::copy(&mut resp, &mut file);
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp_path);
        }
        let bytes = result?;
        std::fs::rename(&tmp_path, &pbf_path)?;
        info!("  Downloaded {} MB", bytes / 1_000_000);
    } else {
        info!("  Using cached PBF: {:?}", pbf_path);
    }

    // Step 2: osmium tags-filter for natural=water
    // Always run — the water PBF is deleted during cleanup, so caching never applies.
    info!("  Filtering for natural=water...");
    let status = Command::new("osmium")
        .arg("tags-filter")
        .arg(pbf_path.as_os_str())
        .arg("nwr/natural=water")
        .arg("-o")
        .arg(water_pbf_path.as_os_str())
        .arg("--overwrite")
        .status()
        .context("Failed to run osmium tags-filter")?;
    if !status.success() {
        anyhow::bail!("osmium tags-filter failed for {}", file_name);
    }

    // Step 3: osmium export to GeoJSON, one feature per line
    info!("  Exporting to GeoJSON...");
    let status = Command::new("osmium")
        .arg("export")
        .arg(water_pbf_path.as_os_str())
        .arg("-o")
        .arg(geojson_path.as_os_str())
        .args(["-f", "geojsonseq", "-x", "print_record_separator=false"])
        .arg("--overwrite")
        .status()
        .context("Failed to run osmium export")?;
    if !status.success() {
        anyhow::bail!("osmium export failed for {}", file_name);
    }

    // Step 4: Parse GeoJSON, clip to the corridors, filter by water type
    let features = std::fs::read_to_string(&geojson_path)?;
    let polygons = features
        .par_lines()
        .map(|line| passage_polygons(line, corridors))
        .collect::<Result<Vec<_>>>()?
        .concat();

    // Cleanup intermediate files (keep PBF cache)
    let _ = std::fs::remove_file(&geojson_path);
    let _ = std::fs::remove_file(&water_pbf_path);

    Ok(polygons)
}

/// The polygons of one GeoJSON feature that are passage water in a corridor.
fn passage_polygons(line: &str, corridors: &[Bbox]) -> Result<Vec<Polygon<f64>>> {
    let feature: geojson::Feature = line.parse().context("Failed to parse GeoJSON")?;
    let tag = |key: &str| {
        let value = feature.properties.as_ref().and_then(|p| p.get(key));
        value.and_then(|v| v.as_str()).unwrap_or("")
    };
    let Some(geometry) = &feature.geometry else {
        return Ok(vec![]);
    };
    if tag("natural") != "water" {
        return Ok(vec![]);
    }
    let mut polygons = geojson_geometry_to_polygons(&geometry.value);
    polygons.retain(|poly| {
        corridors.iter().any(|&c| polygon_intersects_bbox(poly, c))
            && is_passage_water(tag("water"), poly)
    });
    Ok(polygons)
}

fn geojson_geometry_to_polygons(value: &geojson::GeometryValue) -> Vec<Polygon<f64>> {
    match value {
        geojson::GeometryValue::Polygon { coordinates } => {
            coords_to_polygon(coordinates).into_iter().collect()
        }
        geojson::GeometryValue::MultiPolygon { coordinates } => coordinates
            .iter()
            .filter_map(|c| coords_to_polygon(c))
            .collect(),
        _ => vec![],
    }
}

fn position_to_coord(p: &geojson::Position) -> Option<Coord<f64>> {
    if p.len() < 2 {
        return None;
    }
    Some(Coord { x: p[0], y: p[1] })
}

fn coords_to_polygon(coords: &[Vec<geojson::Position>]) -> Option<Polygon<f64>> {
    if coords.is_empty() {
        return None;
    }
    let exterior = LineString::new(coords[0].iter().filter_map(position_to_coord).collect());
    if exterior.0.len() < 3 {
        return None;
    }
    let holes: Vec<LineString<f64>> = coords[1..]
        .iter()
        .map(|ring| LineString::new(ring.iter().filter_map(position_to_coord).collect()))
        .filter(|ls| ls.0.len() >= 3)
        .collect();
    Some(Polygon::new(exterior, holes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square of `size` degrees at (lon 0, lat 0) with the given tags.
    fn square(tags: &str, size: f64) -> String {
        format!(
            r#"{{"type":"Feature","properties":{{{tags}}},"geometry":{{"type":"Polygon","coordinates":[[[0,0],[{size},0],[{size},{size}],[0,{size}],[0,0]]]}}}}"#
        )
    }

    #[test]
    fn keeps_passage_water_by_tag_size_and_place() {
        let near = [Bbox::new(5.0, 5.0, 6.0, 6.0), Bbox::new(0.0, 0.0, 1.0, 1.0)];
        let count = |tags: &str, size: f64, corridors: &[Bbox]| {
            passage_polygons(&square(tags, size), corridors)
                .unwrap()
                .len()
        };
        let river = r#""natural":"water","water":"river""#;
        assert_eq!(count(river, 0.001, &near), 1, "small, but a river");
        assert_eq!(count(river, 0.001, &near[..1]), 0, "outside the corridor");
        for tag in ["harbour", "estuary", "lagoon"] {
            let tags = format!(r#""natural":"water","water":"{tag}""#);
            assert_eq!(count(&tags, 0.001, &near), 1, "{tag}");
        }
        let untagged = r#""natural":"water""#;
        assert_eq!(count(untagged, 0.01, &near), 1, "1.2 km2");
        assert_eq!(count(untagged, 0.005, &near), 0, "0.3 km2");
        let pond = r#""natural":"water","water":"pond""#;
        assert_eq!(count(pond, 0.01, &near), 0);
        assert_eq!(count(r#""natural":"wetland""#, 0.01, &near), 0);
    }
}

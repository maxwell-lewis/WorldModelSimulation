#!/usr/bin/env bash
# Fetch the Earth textures used by lbg-viz.
#
# All three are NASA imagery in the public domain. They are not checked into the
# repository, and the app runs without them: it falls back to flat procedural
# colours and logs which files were missing.
set -euo pipefail

dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/assets/textures"
mkdir -p "$dir"

fetch() {
    local name="$1" url="$2"
    if [[ -s "$dir/$name" ]]; then
        echo "have $name"
        return
    fi
    echo "fetching $name"
    curl -sSL -o "$dir/$name" "$url"
}

# Blue Marble Next Generation, topography and bathymetry, December 2004.
fetch earth_color.jpg \
    "https://eoimages.gsfc.nasa.gov/images/imagerecords/73000/73909/world.topo.bathy.200412.3x5400x2700.jpg"
# Earth at night, city lights.
fetch earth_night.jpg \
    "https://eoimages.gsfc.nasa.gov/images/imagerecords/55000/55167/earth_lights_lrg.jpg"
# Combined cloud cover.
fetch earth_clouds.jpg \
    "https://eoimages.gsfc.nasa.gov/images/imagerecords/57000/57747/cloud_combined_2048.jpg"

echo "done: $dir"

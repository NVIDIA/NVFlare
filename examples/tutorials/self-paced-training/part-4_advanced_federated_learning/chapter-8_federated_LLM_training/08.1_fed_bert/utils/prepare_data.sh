#!/usr/bin/env bash
set -eu
for clients in 4 2; do
    echo "$clients-client"
    python3 utils/data_split.py --data_path "$1" --num_clients "$clients" --random_seed 0 --site_name_prefix 'site-'
done

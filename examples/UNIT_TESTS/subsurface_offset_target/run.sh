python code/params.py

rm rdrgrm/*.txt
../../../src/CUDA/build/sim "inputs/params_5000.json" "inputs/facets.fct" inputs/target5000.txt "rdrgrm/5000" --overwrite
../../../src/CUDA/build/sim "inputs/params_0250.json" "inputs/facets.fct" inputs/target0250.txt "rdrgrm/0250" --overwrite

python code/output.py

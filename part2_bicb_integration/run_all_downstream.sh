#!/bin/bash
for m in LightGBM CatBoost HillMeta PowerLawMeta PiecewisePLMeta SplineMeta GPMeta; do
  echo "### $m ###"
  python eval_downstream.py $m 3 2>&1 | grep -E "\[.*\] adv|===" 
done
echo "ALL DOWNSTREAM DONE"

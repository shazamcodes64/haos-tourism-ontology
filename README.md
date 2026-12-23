# HAOS: how much does the ontology help?

Code, data and results for the paper *How Much Does the Ontology Help? A Hybrid Adaptive Similarity for Explainable Tourism Recommendation, Tested on Foursquare Check-ins* (draft in `paper/`).

HAOS learns how much each level of a category hierarchy should count and blends that with co-visit statistics. It beats Wu-Palmer similarity at predicting new categories (NDCG@10 +0.021 to +0.081 in six category universes). Almost all of the gain comes from behaviour. Removing the taxonomy changes NDCG@10 by at most 0.005.

## Run it

```sh
pip install -r requirements.txt
sh setup_data.sh
cd code
```

| Paper | Command (from `code/`) |
|---|---|
| Tables 4, 5, Fig. 2, 3 | `python haos_experiment.py nyc` (also `tky`, and `nyc food`, `nyc leisure`, `tky food`, `tky leisure`) |
| Table 8, Fig. 4 | `python haos_coldstart.py nyc` and `tky`, then `haos_audit.py` |
| Tables 10a, 10b | `python haos_taxsvd.py nyc tky nyc:food tky:food nyc:leisure tky:leisure nyc:attractions tky:attractions` |
| Table 9 | `python haos_rbo.py` and `haos_audit.py` |
| Tables 6, 7 | `python haos_audit.py` |
| Table 11, Fig. 5 | `python ooty_capacity_sim.py` |
| Section 6.1 | `python ontology_xai_demo.py` |
| All tables and figures | `python gather_numbers.py`, then `python make_figures.py` |
| The Word file | `node build_paper.js` (needs `npm install docx`) |

The scripts read each other's `results_*.json`, so run `haos_experiment.py` first. The result files used in the paper are already in `code/`.

## Data

- `data/nyc.csv.gz`, `data/tky.csv.gz`: Foursquare check-ins from New York and Tokyo, April 2012 to February 2013, collected by Yang et al. Copied from [a public CSV mirror](https://github.com/ruslansco/Foursquare-Data-Analysis); the original is on [the authors' page](https://sites.google.com/site/yangdingqi/home/foursquare-dataset). If you use the data, cite: D. Yang, D. Zhang, V. W. Zheng, Z. Yu, "Modeling user activity preference by leveraging user spatial temporal characteristics in LBSNs", IEEE Trans. SMC: Systems 45(1), 129-142, 2015.
- `data/category_hierarchy.json`: Foursquare venue categories, copied from [nhatbui/cf_mab](https://github.com/nhatbui/cf_mab).

These files belong to their original authors.

**The Ooty part is simulated.** Place attributes, capacities and tourists in `ontology_xai_demo.py`, `ooty_capacity_sim.py` and `ooty_tourism_ontology.ttl` are placeholders, not measurements.

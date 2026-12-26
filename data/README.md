# Benchmark inputs

Each dataset has its own drug order and event vocabulary. A row in `drugs.csv` contains `drug_id,smiles`. Interaction files contain `d1,d2,type`, where the last field is the original zero-based annotation. Preserve the order of the two drugs. Use unordered pairs only to detect overlaps and repeated records. Do not combine the numerical event IDs across datasets.

## Sources and preprocessing

- **Deng** uses the [DDIMDL benchmark](https://github.com/YifanDengWHU/DDIMDL) as prepared in [MHAFR-DDI](https://github.com/lml-mengli/MHAFR-DDI). Each `split_0` through `split_4` folder holds one supplied partition of the same records. Read one split at a time. Concatenating all five repeats the benchmark.
- **Ryu** derives from [DeepDDI](https://doi.org/10.1073/pnas.1803294115). The source package attributes the interaction records to [MRCGNN](https://github.com/Zhankun-Xiong/MRCGNN) and the molecular list to MHAFR-DDI. The input file pools the ordered records from a complete source partition. The loader removes unordered pairs with multiple event labels, then reconstructs an event-stratified split using the requested split index as the seed. These are reconstructed partitions.
- **Dataset2** uses the project conversion of [MDF-SA-DDI](https://github.com/SII-ShenggengLin/MDF-SA-DDI) from `Dataset2_DDI/df_extraction_cleanxiaoyu50.csv` and `Dataset2_drug/drug_information_del_noDDIxiaoyu50.csv`. The pooled file keeps repeated pairs and self-pairs and does not encode the case-study split. The local event IDs follow the converted mechanism and action labels. `case_study_records()` excludes pairs present in Deng or the original Ryu records in either orientation. The three-view metric graph skips self-pairs and retains the first training record for each unordered pair.

The two pooled interaction files are sorted by the source fields. Original drug list order is retained for all datasets. The published inputs contain molecular strings and source event labels only. The test labels are ground truth for evaluation. Never pass them to a predictor.

## Attribution and use

Please cite the original benchmark authors and acknowledge [DrugBank](https://go.drugbank.com/) when using these DrugBank-derived records. The software license in [third-party notices](../THIRD_PARTY_NOTICES.md) covers the credited code. The datasets retain their applicable source terms. Check [DrugBank's terms](https://trust.drugbank.com/drugbank-trust-center/drugbank-terms-of-service) and applicable permissions for your use or redistribution.

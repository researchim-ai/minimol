# Own source-pretrained variable RNA models:local research review

Reviewed2026-12-03. Continuation of Sample2019_Replicate1_Attribution.md,
Sample2019_Rank_Benchmark_Review.md and Sample2019_Variable_Training_Review.md.
Source/submitterrights remain **LOCAL_USE;no data/model redistribution approval**.
No external payload/modelweights acquired in this stage. No publicupload.

Source:GSM3130435,our own239887TRAIN/20000validation development models,paired
Gated37k andindependentOptimus-style474681,seed11/29/47,30epochs,identicaldataSHA
040d3d3c1e2bd3db525b17029dafaff3641dd8964d2e204223283bc3a42af60f.
Target:GSM4084997,pinned067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c,
own45027randomTRAIN/5558validation;test5586/human3431 reassessed onlyaftermodelslock.
Prior-input suffix-family exclusion remains;no source labels reopened fornewtraining.

Bothfamilies receive the sameown-sourcepretraining andsame90epoch targetfine-tuning.
Full100ntheads initialized from source50nthead/rightalignment;standardized50ntfunction
preserved,then targetlabels normalized withtargetTRAIN statistics. This is supervised
transfer,not clinicalcalibration or distillation usingteacherpredictions. Human/test
labels excludedfromfit/scaler/weight/memberselection. Newassessment explicitly records
that thisbenchmark was previouslyviewed;not freshblind or externalpublishedSOTA.

Primary sources:https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130435
and https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997 .
GEOterms:https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html .
Studycontext:https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/ .
These public links do not establish CC0/commercial/modelrelease rights.

Architecturesandcode independentlyimplemented;GPLauthornotebooks remainread-only
ignoredcaches,not imported/executed/vendored. Allnewweights/checkpoints/predictions
areignoredartifacts. Futureinferencebundle must omit optimizer/checkpoints and
training/validationlabeltables;publishing anentirerunfolder is not authorized.

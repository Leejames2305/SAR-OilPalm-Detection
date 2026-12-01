# Late2026 Sentinel2 condition and within-year change

Source COPERNICUS/S2_SR_HARMONIZED linked CloudScore+; three2026 windows earlyApril15–July15,lateAugust15–November15,latestSeptember15–November25(exclusiveend). Retrospective acquisition throughNovember25; not a forecasting model atJune/October. Cloudiness<85,SCL4–7,cs_cdf>=.65 for median andp75; same-windowSCLmedian fallback, p75fallbackmedian. EPSG32648/10m sampling;20mred-edge/SWIR retains20mnative support,no superresolution.

Indices NDVI=(B8-B4)/(B8+B4),NDRE=(B8A-B5)/(B8A+B5),NDMI=(B8-B11)/(B8+B11),NBR=(B8-B12)/(B8+B12),PSRI=(B4-B2)/B6,EVI2=2.5*(NIR-red)/(NIR+2.4red+1),NIRv=NIR*NDVI,CIred=B7/B5-1,MTCI=(B6-B5)/(B5-B4)clipped[-2,10],GRVI=(B3-B4)/(B3+B4).SR=DN/10000;denominatorfloor.01. Medianpoint,medianminus40mcircularfocalmean,p75,20mSD,strictNDVIcount(nobs); late/ latestminus early for all exceptcounts. All point means sampledreduceRegions(mean)at10m. Fixed indices/windows independent oflabels.

7220x206 exactoriginalestate/Long/Lat keys,zeroNaNs/duplicates, noforbidden columns. Extract.py reproducesviaEE,rawshardsinreport/provenance/recent_optical. No labels,fittedpredictions,networkorEE at inference. Later-season condition can reflect disease,management,weather or artifacts; cross-estate signs and block/coarse/buffer controls required. No assumption thatcondition implies causal pathogen identity.

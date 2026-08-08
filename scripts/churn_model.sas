
proc import datafile='/home/u50297477/Churn_telecom.csv'
  out=dataset
  dbms=csv
  replace;
run;

*Create the training sample;

proc surveyselect data=dataset rate = 0.7
    out=selected outall
    method=srs    
    seed=1;       
run;

*Create train sample;

data train_sample(drop = selected);
  set selected;
  
  where selected = 1;
run;

*Create the test sample;

data test_sample(drop = selected);
  set selected;
  
  where selected = 0;
run;

       
proc logistic data = train_sample descending;
        
  model churn(event = '1') = 	rev_Mean	mou_Mean	totmrc_Mean	da_Mean	ovrmou_Mean	ovrrev_Mean	vceovr_Mean	datovr_Mean	roam_Mean
  rev_Range	mou_Range	totmrc_Range	da_Range	ovrmou_Range	ovrrev_Range	vceovr_Range	
;
run;

*In-sample predictions;

proc logistic data = train_sample descending;
  model churn(event = '1') = 	rev_Mean	mou_Mean	totmrc_Mean	da_Mean	ovrmou_Mean	ovrrev_Mean	vceovr_Mean	datovr_Mean	roam_Mean
  rev_Range	mou_Range	totmrc_Range	da_Range	ovrmou_Range	ovrrev_Range	vceovr_Range	
;
 output out=predict pred=phat;
 store model_logistic;
run;

*Out - of sample predictions;

proc plm source=model_logistic;
score data=test_sample out=test_scored predicted=p / ilink;
run;






#!/bin/bash
# Zero-shot R2R + UniShape features on the 30 additional datasets.
# Run from the root directory, e.g.:  bash scripts/addition30_r2r_zeroshot.sh

python main_r2r_zeroshot.py --dataset Tools --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset SharePriceIncrease --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset ShakeGestureWiimoteZ_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset PLAID_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset PickupGestureWiimoteZ_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset PhoneHeartbeatSound --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset MelbournePedestrian_nmv --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset KeplerLightCurves --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset GesturePebbleZ2_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset GesturePebbleZ1_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset GestureMidAirD3_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset GestureMidAirD2_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset GestureMidAirD1_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset FloodModeling3_disc --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset FloodModeling2_disc --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset FloodModeling1_disc --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset ElectricDeviceDetection --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset DodgerLoopWeekend_nmv --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset DodgerLoopGame_nmv --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset DodgerLoopDay_nmv --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset Covid3Month_disc --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset Colposcopy --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AsphaltRegularityUni_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AsphaltPavementTypeUni_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AsphaltObstaclesUni_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AllGestureWiimoteZ_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AllGestureWiimoteY_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AllGestureWiimoteX_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AconityMINIPrinterSmall_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;
python main_r2r_zeroshot.py --dataset AconityMINIPrinterLarge_eq --save_path r2r_zeroshot_addition30.csv --cuda cuda:0;

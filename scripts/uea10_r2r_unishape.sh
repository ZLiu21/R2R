#!/bin/bash
# R2R + UniShape fine-tuning on the 10 UEA multivariate datasets.
# Run from the root directory, e.g.:  bash scripts/uea10_r2r_unishape.sh

python main_r2r_unishape_10uea.py --datasets CharacterTrajectories --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets DuckDuckGeese --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets EigenWorms --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets FaceDetection --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets HandMovementDirection --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets Handwriting --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets MotorImagery --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets NATOPS --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets SelfRegulationSCP2 --save_path r2r_unishape_uea10.csv --cuda cuda:0;
python main_r2r_unishape_10uea.py --datasets SpokenArabicDigits --save_path r2r_unishape_uea10.csv --cuda cuda:0;

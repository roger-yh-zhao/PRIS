#######################################################
cd PWM
python ../train_model_seq.py --config config.json
python ../train_model_seq.py --config config_ft.json
#######################################################
cd docking
python ../train_model_score.py --config config.json
python ../train_model_score.py --config config_ft.json
#######################################################
cd screening_MS2
python ../train_model_seq.py --config config.json
python ../train_model_seq.py --config config_ft.json
#######################################################
cd screening_apt
python ../train_model_score.py --config config_score.json
python ../train_model_score.py --config config_score_ft.json
python ../train_model_seq.py --config config_seq.json
python ../train_model_seq.py --config config_seq_ft.json


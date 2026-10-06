import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GENREC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(GENREC_ROOT))
from genrec.trainers.music4all_tiger_nar_trainer import train
if __name__ == '__main__':
    train(epochs=200, batch_size=256, infer_batch_size=64, learning_rate=0.0001, weight_decay=0.0, processed_dir=str(ROOT / 'processed'), sid_type='content', l_history=20, k_target=10, min_sessions=50, n_test_sessions=10, n_valid_sessions=5, train_step=5, num_layers=4, num_decoder_layers=4, d_model=128, d_ff=1024, num_heads=6, dropout_rate=0.1, codebook_size=256, sem_id_dim=4, full_scoring=True, early_stop_patience=10, eval_valid_every_n_epochs=3, save_dir=str(ROOT / 'out/tiger_nar/music4all/e2_fullscore'), seed=42)

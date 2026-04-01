from model import Autoencoder
import lightning as L
import whisper
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import RichProgressBar
from torch.utils.data import Dataset, DataLoader
import sys
import torch
import gc

# ==========================================================
# Dataset Definition
# ==========================================================
class AudioDataset(Dataset):
    def __init__(self, ff):
        with open(ff, 'r') as f:
            file_list = f.readlines()
            file_list = [ff.strip() for ff in file_list]
        self.file_list = file_list

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        path = self.file_list[idx]
        audio = whisper.load_audio(path)
        length = int(len(audio) / 16000 / 30 * 1500)
        padded_audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(padded_audio)
        return mel, length


# ==========================================================
# Utility Function
# ==========================================================
def get_ceiling(x):
    a = 5454.325
    b = -7.1895
    return int((a / x) + b)


# ==========================================================
# Callback Factory (returns fresh callbacks each run)
# ==========================================================
def make_callbacks():
    early_stop = EarlyStopping(
        monitor='val_ae_loss',
        mode='min',
        min_delta=0.0001,
        patience=15
    )
    progress_bar = RichProgressBar(leave=False)
    return [progress_bar, early_stop], early_stop


# ==========================================================
# Data setup
# ==========================================================

#top_ks = [25, 80]
#latents = [16000]
top_ks = [45]
latents = [16000]

l1 = 0
pool_size = 1

backbone = whisper.load_model("base")

manifest_train = ???
manifest_val = ???

train_loader = DataLoader(
    AudioDataset(manifest_train),
    num_workers=16,
    batch_size=16,
    persistent_workers=True,
    pin_memory=True
)

valid_loader = DataLoader(
    AudioDataset(manifest_val),
    num_workers=16,
    batch_size=16,
    persistent_workers=True,
    pin_memory=True
)


# ==========================================================
# Training Loop
# ==========================================================
for k in top_ks:
    for latent in latents:
        print(f"\n=== Training model with top_k={k}, latent={latent} ===")

        model = Autoencoder(
            n_latents=latent,
            n_inputs=512,
            k=k,
            dataset=manifest_train,
            l1_weight=l1,
            learning_rate=1e-4,
            model=backbone,
            pool_size=pool_size,
            step_size=1,
            ceiling=get_ceiling(pool_size),
        )

        callbacks, early_stop_callback = make_callbacks()

        logger = TensorBoardLogger(
            "grid_search_new",
            name=f"topk_{k}_latent_{latent}_l1_{l1}_pool_{pool_size}_base_en"
        )

        trainer = L.Trainer(
            max_epochs=60,
            logger=logger,
            val_check_interval=0.2,
            # enable_checkpointing=False,
            callbacks=callbacks
        )

        print("\n---- Trainer config ----")
        print(f"max_epochs: {trainer.max_epochs}")
        print(f"val_check_interval: {trainer.val_check_interval}")
        print(f"limit_train_batches: {trainer.limit_train_batches}")
        print(f"limit_val_batches: {trainer.limit_val_batches}")
        print(f"len(train_loader): {len(train_loader)}")
        print("---- End ----\n")

        print("[RUN] Starting training...")
        trainer.fit(model, train_loader, valid_loader)
        print("[DONE] Training finished.")

        # ==========================================================
        # CUDA Cleanup between runs
        # ==========================================================
        del trainer
        del model
        del logger
        del callbacks

        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.synchronize()

        print(f"Finished run top_k={k}, latent={latent} and cleared GPU memory.")

        # ==========================================================
        # Safety Check: Stop if early stopping triggered too early
        # ==========================================================
        stopped_epoch = early_stop_callback.stopped_epoch
        best_score = early_stop_callback.best_score

        print("---- Early Stopping Diagnostics ----")
        print(f"Stopped epoch: {stopped_epoch}")
        print(f"Best score: {best_score}")
        print(f"Monitor: {early_stop_callback.monitor}")
        print(f"Min delta: {early_stop_callback.min_delta}")
        print("---- End Diagnostics ----")

        if stopped_epoch < 1:
            print(f"\n[ERROR] Early stopping triggered before completing 1 epoch "
                  f"(stopped_epoch={stopped_epoch}).\n"
                  f"This likely indicates a training or logging issue.\n"
                  f"Aborting remaining runs.")
            sys.exit(1)


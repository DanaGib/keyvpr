"""Epoch and W&B logging hooks shared by the Lightning modules."""


class EpochLoggingMixin:
    """Provides ``on_fit_start`` and ``on_train_epoch_end``.

    The host module must define ``_loss_acc``, a ``utils.LossAccumulator``.
    """

    def on_fit_start(self) -> None:
        """Bind W&B metric x-axes once the run is initialized."""
        import wandb
        wandb.define_metric("trainer/global_step")
        wandb.define_metric("train/*", step_metric="trainer/global_step")
        wandb.define_metric("train_epoch/*", step_metric="epoch")

    def on_train_epoch_end(self) -> None:
        """Log epoch-level loss averages."""
        avgs = self._loss_acc.epoch_averages()
        logs = {
            "train_epoch/ms_loss": avgs["ms"],
            "train_epoch/total_loss": avgs["total"],
            "train_epoch/hard_pairs_avg": avgs["hard_pairs_avg"],
        }
        sched = self.lr_schedulers()
        if sched is not None:
            logs["train_epoch/learning_rate"] = sched.get_last_lr()[0]
        for key, value in logs.items():
            self.log(key, value, on_step=False, on_epoch=True)
        self._loss_acc.reset_epoch()

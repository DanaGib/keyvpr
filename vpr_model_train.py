"""Training-step mixin for the SALAD VPRModel."""
import torch


class TrainingMixin:
    """Provides ``training_step`` and the gradient-norm hook."""

    def _vpr_loss(self, descriptors, labels):
        """Compute the configured metric loss.

        Args:
            descriptors: L2-normalised global descriptors ``[B, D]``.
            labels: Place-id integer labels ``[B]``.

        Returns:
            Tuple of ``(loss, number of hard pairs)``.
        """
        if self.miner is not None:
            mined = self.miner(descriptors, labels)
            loss = self.loss_fn(descriptors, labels, mined)
            nb_hard = len(set(mined[0].detach().cpu().numpy()))
        else:
            loss = self.loss_fn(descriptors, labels)
            nb_hard = 0
            if isinstance(loss, tuple):
                loss, _ = loss
        return loss, nb_hard

    def training_step(self, batch, batch_idx):
        """Run one SALAD training step and log the metric loss."""
        places, labels = batch
        bs, n, ch, h, w = places.shape
        images = places.view(bs * n, ch, h, w)
        labels = labels.view(-1)
        descriptors = self(images)
        loss, nb_hard = self._vpr_loss(descriptors, labels)
        self.log("train/ms_loss", loss.item(), on_step=True, on_epoch=False, logger=True)
        self.log(
            "train/total_loss", loss.item(), on_step=True, on_epoch=False,
            prog_bar=True, logger=True,
        )
        self.log(
            "train/hard_pairs", float(nb_hard), on_step=True, on_epoch=False, logger=True,
        )
        self._loss_acc.update(loss.item(), 0.0, loss.item(), nb_hard, 0.0)
        self._loss_acc.maybe_print_interval(self.global_step, self.current_epoch)
        if getattr(self, "last_fallback_rate", None) is not None:
            self.log(
                "train/fallback_rate", float(self.last_fallback_rate),
                on_step=True, on_epoch=False, logger=True,
            )
        return {"loss": loss}

    def on_before_optimizer_step(self, optimizer) -> None:
        """Log the total gradient norm before each optimiser step."""
        norms = [p.grad.detach().norm() for p in self.parameters() if p.grad is not None]
        if norms:
            self.log(
                "train/grad_norm", torch.stack(norms).norm().item(),
                on_step=True, on_epoch=False, logger=True,
            )

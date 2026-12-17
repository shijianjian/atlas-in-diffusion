"""Fast checks of the recovery code that need neither weights nor a GPU. Run: pytest tests/test_pipeline.py"""
import os, sys, types
import pytest, torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas import pipeline as P
from ddpm.trajectory import Trajectory
from generic.ddpm import UNet, schedule, recover


def test_zero_reverse_steps_is_an_error():
    stub = types.SimpleNamespace(age_condition=False)
    with pytest.raises(ValueError, match="0 reverse steps"):
        P.recover_latent(stub, None, tstar=P.TIMESTEPS - 1)


def test_age_needs_the_finetuned_generator():
    stub = types.SimpleNamespace(age_condition=False)
    with pytest.raises(ValueError, match="no age conditioning"):
        P.recover_latent(stub, None, age=50)


class _Net(nn.Module):
    def __init__(self, film):
        super().__init__()
        self.body = nn.Linear(4, 4)
        if film:
            self.age_film = nn.Linear(4, 8)


def test_checkpoint_check_zeroes_missing_age_film_and_rejects_the_rest():
    old = _Net(film=False).state_dict()
    net = _Net(film=True); P.load_state_dict_checked(net, old)            # legacy checkpoint: allowed,
    assert float(net.age_film.weight.abs().max()) == 0 and float(net.age_film.bias.abs().max()) == 0   # and inactive
    with pytest.raises(RuntimeError, match="does not match"):
        P.load_state_dict_checked(_Net(film=True), {"age_film.weight": torch.zeros(8, 4), "age_film.bias": torch.zeros(8)})
    with pytest.raises(RuntimeError, match="does not match"):
        P.load_state_dict_checked(_Net(film=False), _Net(film=True).state_dict())   # unexpected keys


def test_posterior_mean_iteration_has_no_noise_term():
    diff = Trajectory(channels=2, timesteps=P.TIMESTEPS, loss_type="l1")
    denoise = lambda x, t, y=None, res=None, **kw: 0.1 * x                # any deterministic denoiser
    x_T = torch.randn(1, 2, 4, 4, 4, generator=torch.Generator().manual_seed(0))
    ts = list(range(999, 989, -1))
    torch.manual_seed(1); a = diff.posterior_mean_iteration(denoise, x_T, y=None, res=None, timesteps=ts)
    torch.manual_seed(2); b = diff.posterior_mean_iteration(denoise, x_T, y=None, res=None, timesteps=ts)
    assert torch.equal(a, b)                                              # independent of the global seed
    assert not torch.equal(a, x_T) and torch.isfinite(a).all()
    # one step equals the posterior mean of the reverse transition
    t = torch.full((1,), 999, dtype=torch.long)
    mean, _, _ = diff.p_mean_variance(denoise_fn=denoise, x=x_T, y=None, res=None, t=t, clip_denoised=True)
    assert torch.equal(mean, diff.posterior_mean_iteration(denoise, x_T, y=None, res=None, timesteps=[999]))


@pytest.mark.parametrize("dims,shape", [(2, (3, 16, 16)), (3, (1, 8, 8, 8))])
def test_generic_recover_modes(dims, shape):
    torch.manual_seed(0)
    net = UNet(dims=dims, channels=shape[0], ch=8, td=16).eval()
    sched = schedule("linear" if dims == 2 else "cosine", "cpu")
    run = lambda seed, mode: recover(net, sched, shape, seed, mode, tstar=989)
    assert run(0, "mean").shape == shape
    assert torch.equal(run(0, "mean"), run(0, "mean"))                    # seeded and deterministic
    assert not torch.equal(run(0, "mean"), run(1, "mean"))                # the seed sets x_T
    assert not torch.equal(run(0, "mean"), run(0, "stoch"))               # sampling adds noise
    assert torch.equal(run(0, "ddim0"), run(0, "ddim0"))

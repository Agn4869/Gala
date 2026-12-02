import pytest
np=pytest.importorskip("numpy")
torch=pytest.importorskip("torch")
from gala.learning.data import pack_observation,load_dataset


def test_observation_contract():
    obs=pack_observation(np.zeros(29),np.zeros(29),np.zeros(3),
        [0,0,-1],[1,0],0,[.2,-.1,.3],0,[0,0,0])
    assert obs.shape==(75,)
    assert obs.dtype==np.float32


def test_reference_validation(tmp_path):
    ref=np.tile([0,0,0,1,0,0,0,0,1],(2,25)).astype(np.float32)
    p=tmp_path/"data.npz"
    np.savez(p,reference=ref,obs=np.zeros((2,75),np.float32))
    r,o=load_dataset(p,True)
    assert tuple(r.shape)==(2,225)
    assert tuple(o.shape)==(2,75)
    ref[0,3]=0
    np.savez(p,reference=ref)
    with pytest.raises(ValueError):
        load_dataset(p)

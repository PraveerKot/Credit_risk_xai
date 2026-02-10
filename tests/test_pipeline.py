
from src.data import make_dataset

def test_shapes():
    X,y = make_dataset(n=1000)
    assert len(X) == len(y) == 1000
    assert {'income','dti','fico','late','util','age','term'} <= set(X.columns)

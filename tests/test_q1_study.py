import numpy as np
from src.q1.study import rolling, periods
from src.q1.support import counts

def test_past_only_with_missing_hours_and_two_ports():
    t=np.array([0,0,1,3,4,4,5,8])
    cells=np.array([1,1,2,1,1,2,2,1])
    y=np.array([1,1,1,0,1,0,0,1])
    u=rolling(t,cells,y,9,window=3)
    for i,h in enumerate(t):
        ix=(t<h)&(t>=h-3)&(cells==cells[i])
        assert u[i]==(1+y[ix].sum())/(2+ix.sum())
    assert u[-1]==.5

def test_support_falls_back_to_same_start_state_only():
    t=np.array([0,1,2,710,719,720,720,721])
    c=np.array([1,1,1,49,3,2,49,2])
    y=np.array([1,0,1,0,1,0,0,0])
    n,p,q=counts(t,c,y,t>=0,t>=720,722,168)
    assert n.tolist()==[0,1,0]
    np.testing.assert_allclose(p,[.5,1/3,.5])
    np.testing.assert_allclose(q,[4/6,1/3,4/6])
    y[t>=720]=1
    np.testing.assert_allclose(counts(t,c,y,t>=0,t>=720,722,168)[2],q)

def test_windows_have_observed_outcomes_only_and_no_gaps():
    p=list(periods(1000))
    assert p==[(0,720,888),(168,888,1000)]
    assert all((b-1)+1<=b and b-a==720 for a,b,e in p)

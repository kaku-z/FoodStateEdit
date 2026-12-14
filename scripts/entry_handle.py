"""Also keep the actual handle end beyond the right-hand edge."""
from entry_emit import solve,sys,SRC,OUT


if __name__=='__main__':
    assert len(sys.argv)==3 and all(arg.isalnum() for arg in sys.argv[1:])
    solve(SRC/sys.argv[2],OUT/sys.argv[1]/(sys.argv[2]+'_fork'),outside=True)

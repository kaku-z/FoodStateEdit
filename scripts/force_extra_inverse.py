"""Run the existing inverse line-of-action proposal stage on an audited failed transfer."""
from force_extra import run, argparse, DEST, sha, read, save
from force_inverse import run as inverse


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=['s07','s08'])
    p.add_argument('tag')
    p.add_argument('--previous',required=True)
    p.add_argument('--explanation',required=True)
    a=p.parse_args()
    assert a.explanation.isidentifier()
    def execute(src,name,tag,previous):
        key=src.name+'_chopsticks'
        proof=DEST/a.explanation/key/'explanation.json'
        assert read(proof)['plan']==previous+'/'+key
        inverse(src,tag,previous,a.explanation)
        save(DEST/tag/key/'source_proof.json',dict(version=a.explanation,sha256=sha(proof)))
    run(a.scene,'inverse',a.tag,a.previous,action=execute)


if __name__=='__main__':
    main()


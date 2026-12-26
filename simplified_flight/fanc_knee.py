"""Direct FeCO to motor pool contacts by exact published segment ID, within FANC."""
from collections import Counter,defaultdict
import csv
from hashlib import sha256,sha1
import json
from pathlib import Path
from urllib.request import urlopen


def get(repo,rev,path):
    with urlopen(f'https://raw.githubusercontent.com/{repo}/{rev}/{path}',timeout=60) as response:
        return response.read()


def run():
    roots=json.loads(Path('reports/fanc_motor_pools.json').read_text())
    pools={}
    for r in roots['layers']:
        data=get(roots['repository'],roots['revision'],r['path'])
        if sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()!=r['git_blob']:
            raise ValueError('wrong source layer')
        layer,=[x for x in json.loads(data)['layers'] if x.get('name')=='published FANC neurons']
        members=layer['segments']
        if not members or not all(isinstance(i,str) and i.isdecimal() for i in members):
            raise ValueError('invalid published segment')
        pools[Path(r['path']).stem]=members
    member_list=sum(pools.values(),[])
    if len(set(member_list))!=len(member_list):
        raise ValueError('overlapping pools')
    info=json.loads(Path('reports/feco_reference_sources.json').read_text())
    def table(name):
        path='synapse_tables/'+name+'.csv'
        raw=get(info['repository'].removeprefix('https://github.com/'),info['commit'],path)
        if sha256(raw).hexdigest()!=info['files'][path]['sha256']:raise ValueError(path)
        return [row for row in csv.DictReader(raw.decode('utf-8-sig').splitlines()) if row['valid']=='t']
    sources=defaultdict(set)
    downstream=defaultdict(list)
    for row in table('feco_annotation_table'):
        sources[row['pt_root_id']].add(row['cell_type'])
    for row in table('downstream_feco_annotation_table'):
        downstream[row['pt_root_id']].append([row['classification_system'],row['cell_type']])
    pairs=Counter()
    rows=table('feco_downstream_connections')
    if len(rows)!=len({r['id'] for r in rows}):raise ValueError('duplicate event')
    for r in rows:
        pairs[(r['pre_pt_root_id'],r['post_pt_root_id'])]+=1
    def class_of(x):
        return '|'.join(sorted(sources.get(x,()))) or 'unlabelled'
    targets={y for x,y in pairs}
    out=dict(fanc=roots['revision'],lee=info['commit'],n_posts=len(targets),n_pairs=len(pairs),
             n_events=len(rows),n_sources=len(sources),entries={})
    print('SOURCE',len(rows),len(pairs),len(targets),Counter(class_of(x) for x in sources))
    for name,pool in pools.items():
        entries={}
        total=Counter()
        for b in pool:
            touched={x:n for (x,y),n in pairs.items() if y==b}
            detail=[dict(source=x,kind=class_of(x),n=n) for x,n in sorted(touched.items())]
            group=Counter()
            for x,n in touched.items():group[class_of(x)]+=n
            total.update(group)
            entries[b]=dict(annotation=downstream.get(b),contacts=detail,summary=dict(group))
            print('FANC',name,b,downstream.get(b),dict(group))
        out['entries'][name]=entries
        print('DIRECT',name,len(pool),len(targets.intersection(pool)),len(set(downstream).intersection(pool)),
              sum(total.values()),dict(total))
    folder=Path('vertical')
    folder.mkdir(exist_ok=True)
    (folder/'fanc.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()

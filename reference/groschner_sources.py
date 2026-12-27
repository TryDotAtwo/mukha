"""Inventory of the open repository and article data. No experimental values."""
from hashlib import sha256
from pathlib import Path
import json
from urllib.request import urlopen,Request
from xml.etree import ElementTree as ET


DOI='10.17617/3.8g'
HOST='https://edmond.mpg.de'
BUCKET='https://pmc-oa-opendata.s3.amazonaws.com'
PMC='PMC8891015'


def read(url):
    with urlopen(Request(url,headers={'User-Agent':'MaleCNS source inventory / github.com/TryDotAtwo/mukha'}),timeout=45) as response:
        return response.read()


def dataverse():
    url=HOST+'/api/datasets/:persistentId/?persistentId=doi:'+DOI
    data=json.loads(read(url))['data']['latestVersion']
    files=[]
    for item in data['files']:
        f=item['dataFile']
        files.append(dict(id=f['id'],name=item['label'],path=item.get('directoryLabel'),size=f['filesize'],
                          checksum=f.get('checksum'),restricted=item.get('restricted')))
    print('EDMOND',len(files),sum(i['size'] for i in files))
    for i in files:
        if len(files)<=30 or 'fig' in i['name'].lower():print('ED_FILE',i['name'],i['size'],i['id'])
    return dict(url=url,version=[data['versionNumber'],data['versionMinorNumber']],files=files)


def pmc():
    url=BUCKET+'/?list-type=2&prefix='+PMC+'.'
    response=ET.fromstring(read(url))
    files={e.findtext('{*}Key'):int(e.findtext('{*}Size')) for e in response.findall('{*}Contents')}
    print('OPEN_INDEX',len(files))
    for k,size in files.items():
        if k.lower().endswith(('.xml','.xlsx','.zip','.xls','.csv')):print('OPEN_FILE',k,size)
    return dict(url=url,files=files)


def article():
    url='https://www.ebi.ac.uk/europepmc/webservices/rest/'+PMC+'/fullTextXML'
    raw=read(url)
    root=ET.fromstring(raw)
    links={}
    for item in root.iter():
        href=item.get('{http://www.w3.org/1999/xlink}href','')
        if href.lower().endswith(('.xlsx','.xls','.csv','.zip')):
            links[href]=item.get('id')
    print('ARTICLE_FILES',list(links))
    return dict(url=url,pin=sha256(raw).hexdigest(),files=links)


def run():
    result={}
    for job in (dataverse,pmc,article):
        try:result[job.__name__]=job()
        except (OSError,KeyError,ET.ParseError,ValueError) as e:
            print('UNAVAILABLE',job.__name__,str(e)[:150])
            result[job.__name__]=dict(missing=str(e)[:150])
    folder=Path('vertical')
    folder.mkdir(exist_ok=True)
    (folder/'inventory.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()

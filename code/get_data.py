"""Download the three public datasets into ./data (needs: pip install pyreadr pandas)."""
import io, os, tarfile, urllib.request, pandas as pd, pyreadr
os.makedirs('data',exist_ok=True)
def rda(url,member,out,**k):
    t=tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())); n=[m for m in t.getnames() if m.endswith('/data/'+member)][0]
    open('data/tmp.rda','wb').write(t.extractfile(n).read()); list(pyreadr.read_r('data/tmp.rda').values())[0].to_csv(out,**k); os.remove('data/tmp.rda')
eco='https://codeload.github.com/cran/economiccomplexity/tar.gz/refs/heads/master'; bip='https://codeload.github.com/cran/bipartite/tar.gz/refs/heads/master'
rda(eco,'world_trade_avg_1998_to_2000.rda','data/trade.csv',index=False)
rda(eco,'world_gdp_avg_1998_to_2000.rda','data/gdp.csv',index=False)
rda(bip,'kato1990.rda','data/kato1990.csv')
m=pd.read_csv('https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/dslabs/movielens.csv')
m[['userId','movieId','rating','year','genres']].to_csv('data/movielens.csv',index=False)

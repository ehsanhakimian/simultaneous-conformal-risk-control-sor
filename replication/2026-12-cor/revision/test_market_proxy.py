"""A small schema fixture; the values are invented for testing, not market evidence."""
import numpy as np
import pandas as pd
from market_proxy import reduce_book, FIELDS

def test_reduce_book_arrival_and_crossed(tmp_path):
    day=int(pd.Timestamp('2026-03-01',tz='UTC').value//1000)
    rows=[]
    for offset in (9_000_000,9_900_000,10_100_000,19_900_000):
        row={'local_timestamp':day+offset,'timestamp':day+offset-500}
        for i in range(5):
            row[f'asks[{i}].price']=101+i; row[f'bids[{i}].price']=99-i
            row[f'asks[{i}].amount']=1.; row[f'bids[{i}].amount']=2.
        rows.append(row)
    rows[-1]['asks[0].price']=98
    path=tmp_path/'fixture.csv.gz'; pd.DataFrame(rows).to_csv(path,index=False)
    x,meta=reduce_book(path,'2026-03-01')
    assert list(x.index)==[day+10_000_000]
    assert np.isclose(x.age.iloc[0],.1)
    assert meta['invalid']==1

def test_full_market_workflow_on_invented_books(tmp_path):
    """Exercise the full pipeline without claiming any fixture is market data."""
    from market_proxy import VENUES,DATES,file_name,prepare,evaluate,csv_symbol
    raw=tmp_path/'raw'; out=tmp_path/'out'; raw.mkdir()
    rng=np.random.default_rng(42)
    for date in DATES:
        day=int(pd.Timestamp(date,tz='UTC').value//1000)
        for j,venue in enumerate(VENUES):
            rows=[]; mid=100+np.cumsum(rng.normal(0,.01,130))
            for k in range(130):
                t=day+(k+1)*10_000_000-100_000
                row={'local_timestamp':t,'timestamp':t-1000,'exchange':venue,'symbol':csv_symbol(venue,date)}
                for i in range(5):
                    row[f'asks[{i}].price']=mid[k]+.02+.01*i+j*.001
                    row[f'bids[{i}].price']=mid[k]-.02-.01*i+j*.001
                    row[f'asks[{i}].amount']=.02+rng.uniform(0,.03)
                    row[f'bids[{i}].amount']=.02+rng.uniform(0,.03)
                rows.append(row)
            pd.DataFrame(rows).to_csv(file_name(raw,venue,date),index=False)
    prepare(raw,out); evaluate(out)
    m=pd.read_csv(out/'market_proxy_day_metrics.csv'); assert set(m.date)==set(DATES[-2:]); assert len(m)==28
    assert m.covered_violations.dropna().sum()==0
    assert (out/'input_provenance.json').exists()

def test_kraken_identifier_transition():
    from market_proxy import dataset_symbol, csv_symbol, url
    assert dataset_symbol('kraken', '2026-07-09') == 'XBT-USD'
    assert csv_symbol('kraken', '2026-07-09') == 'XBT/USD'
    assert dataset_symbol('kraken', '2026-07-10') == 'BTC-USD'
    assert csv_symbol('kraken', '2026-07-10') == 'BTC/USD'
    assert url('kraken', '2026-08-01').endswith('/BTC-USD.csv.gz')
    assert csv_symbol('bitstamp', '2026-08-01') == 'BTCUSD'

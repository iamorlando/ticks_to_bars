```python
import pandas as pd
import polars as pl
import pyarrow.dataset as ds
from tick_server.client import TickClient, BarQuery
from tick_server.resampling import plot_bars
```

The dataset consists of tick data available from [Kibot](https://www.kibot.com/) and is completely free. You can [download it here](https://api.kibot.com/?action=history&symbol=WDC&interval=tickbidask&bp=1&user=guest).


# Tick Data Research Demo
This demo allows you to use a simple API to build OHLCV bars from tick data. The API aggregates bars by `time`, `volume`, `tick`, and `dollar` values. You can specify the bar size (e.g. 1 minute, 500k volume, or $10M) and the API will return the corresponding bars.

The Api consists of:
```python
FrameType = Literal["time", "volume", "dollar", "tick"]
class BarQuery(BaseModel):
    start_ts: Union[str, datetime]
    end_ts: Union[str, datetime]
    frame_type: FrameType
    frame_value: float
```
Usage requires a client instance:
```python
client = TickClient.create()
```
- If the tick data is found in parquet files in `data/` they will be used.
- If not then the provided snowflake api will be used.
- If API fails, the parquet files will be generated from the source dataset.
- If the source data set isn't found, 🤯
> [!Warning]
> I have shut down the Snowflake server. To run the demo it is now necessary to download the data set from the link provided above.

You can also set these env variables
|var|default|
|--|-|
|TICK_SOURCE_CSV|WDC_tickbidask.txt|
|TICK_PARQUET_ROOT|data/parquet_cache|
| ~~SNOWFLAKE_QUERY_API_BASE_URL~~ | https://y02u8yy3ol.execute-api.us-east-1.amazonaws.com |

<br/>

>[!Info]
> ~~For your convenience the API requires no authentication. It is however severely rate limited.~~





```python
client = TickClient.create()
```


<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #7fbfbf; text-decoration-color: #7fbfbf">[03/06/26 00:44:54] </span><span style="color: #000080; text-decoration-color: #000080">INFO    </span> Building parquet dataset:                                                             
<span style="color: #7fbfbf; text-decoration-color: #7fbfbf">                    </span>         data/parquet_cache/<span style="color: #808000; text-decoration-color: #808000">src</span>=<span style="color: #800080; text-decoration-color: #800080">64bf66d460b719ea</span>/<span style="color: #808000; text-decoration-color: #808000">build</span>=<span style="color: #800080; text-decoration-color: #800080">5bc7cb70c61c9a59</span>                        
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="color: #7fbfbf; text-decoration-color: #7fbfbf">[03/06/26 00:44:59] </span><span style="color: #000080; text-decoration-color: #000080">INFO    </span> Parquet dataset ready.                                                                
</pre>




```python


START_TS = "2023-06-12 00:00:00"
END_TS   = "2023-06-19 00:00:00"

```


```python
# interface
volume = 500_000.0

bars = BarQuery(
    start_ts=START_TS,
    end_ts=END_TS,
    frame_value=volume,
    frame_type='volume'
)
client.get_bars(bars).head()
```




<div><style>
.dataframe > thead > tr,
.dataframe > tbody > tr {
  text-align: right;
  white-space: pre-wrap;
}
</style>
<small>shape: (5, 12)</small><table border="1" class="dataframe"><thead><tr><th>open</th><th>high</th><th>low</th><th>close</th><th>volume</th><th>vwap</th><th>bar_start_time</th><th>bar_end_time</th><th>bar_start</th><th>bar_end</th><th>frame_type</th><th>frame_value</th></tr><tr><td>f64</td><td>f64</td><td>f64</td><td>f64</td><td>i64</td><td>f64</td><td>datetime[μs, America/New_York]</td><td>datetime[μs, America/New_York]</td><td>i64</td><td>i64</td><td>str</td><td>decimal[7,1]</td></tr></thead><tbody><tr><td>40.01</td><td>40.36</td><td>39.7</td><td>40.255</td><td>499969</td><td>40.111049</td><td>2023-06-12 08:28:16 EDT</td><td>2023-06-12 10:34:27 EDT</td><td>1</td><td>500000</td><td>&quot;volume&quot;</td><td>500000.0</td></tr><tr><td>40.235</td><td>40.35</td><td>39.98</td><td>40.23</td><td>499939</td><td>40.197763</td><td>2023-06-12 10:34:28 EDT</td><td>2023-06-12 11:32:30 EDT</td><td>500001</td><td>1000000</td><td>&quot;volume&quot;</td><td>500000.0</td></tr><tr><td>40.23</td><td>40.38</td><td>40.1052</td><td>40.28</td><td>499295</td><td>40.249934</td><td>2023-06-12 11:32:38 EDT</td><td>2023-06-12 14:37:03 EDT</td><td>1000001</td><td>1500000</td><td>&quot;volume&quot;</td><td>500000.0</td></tr><tr><td>40.28</td><td>40.35</td><td>40.14</td><td>40.245</td><td>497753</td><td>40.252307</td><td>2023-06-12 14:37:09 EDT</td><td>2023-06-12 15:44:56 EDT</td><td>1500001</td><td>2000000</td><td>&quot;volume&quot;</td><td>500000.0</td></tr><tr><td>40.24</td><td>40.31</td><td>40.19</td><td>40.31</td><td>255958</td><td>40.244434</td><td>2023-06-12 15:45:00 EDT</td><td>2023-06-12 15:59:59 EDT</td><td>2000001</td><td>2500000</td><td>&quot;volume&quot;</td><td>500000.0</td></tr></tbody></table></div>




```python
# -------- 1) volume bars --------
volume = 500_000.0

bars = BarQuery(
    start_ts=START_TS,
    end_ts=END_TS,
    frame_value=volume,
    frame_type='volume'
)

bars_vol = client.get_bars(bars)
fig, axes = plot_bars(bars_vol, title=f"Volume Bars ({int(volume):,})", show_volume=True, mav=(3, 10))
```


    
![png](notebooks/example_files/example_6_0.png)
    



```python

# -------- 2) hourly time bars (frame_value = seconds) --------

bars = BarQuery(
    start_ts=START_TS,
    end_ts=END_TS,
    frame_value=3600.0,
    frame_type='time'
)

bars_time = client.get_bars(bars)
fig, axes = plot_bars(bars_time, title=f"Time Bars (1h)", show_volume=True, mav=(3, 10))

```


    
![png](notebooks/example_files/example_7_0.png)
    



```python
# -------- 3) dollar bars --------
dollars = 10_000_000.0
bars = BarQuery(
    start_ts=START_TS,
    end_ts=END_TS,
    frame_value=dollars,
    frame_type='dollar'
)

bars_dol = client.get_bars(bars)
fig, axes = plot_bars(bars_dol, title=f"Dollar Bars (${dollars:,.0f})", show_volume=True, mav=(3, 10))

```


    
![png](notebooks/example_files/example_8_0.png)
    



```python
# -------- 4) tick bars --------
bars = BarQuery(
    start_ts=START_TS,
    end_ts=END_TS,
    frame_value=1_000.0,
    frame_type='tick'
)
bars_tick = client.get_bars(bars)
fig, axes = plot_bars(bars_tick, title=f"Tick Bars ({1_000:,} trades)", show_volume=True, mav=(3, 10))

```


    
![png](notebooks/example_files/example_9_0.png)
    


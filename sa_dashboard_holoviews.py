#!/usr/bin/env python3
# Web dashboard for WT-SANTA data
# Created 14 June 2026 by Sam Gardner <samuel.gardner@ttu.edu>

import argparse
import holoviews as hv
import numpy as np
import panel as pn
import xarray as xr
from glob import glob
from holoviews.streams import RangeX
from holoviews.operation.downsample import downsample1d
import pandas as pd
from functools import lru_cache, partial, reduce
import pydeck as pdk

hv.extension('bokeh', inline=True)
pn.extension(notifications=True, sizing_mode='stretch_width')

def remove_bokeh_logo(plot, element):
    plot.state.toolbar.logo = None

import holoviews.plotting.bokeh.plot as _hvplot
_orig_merge_tools = _hvplot.merge_tools
def _merge_tools_nologo(*args, **kwargs):
    tb = _orig_merge_tools(*args, **kwargs)
    tb.logo = None
    return tb
_hvplot.merge_tools = _merge_tools_nologo

dt_dE = dict()

tab10_colors = {
    'SA1' : '#1f77b4',
    'SA2' : '#ff7f0e',
    'SA3' : '#2ca02c',
    'SA4' : '#d62728',
    'SA5' : '#9467bd',
    'SA6' : '#8c564b',
    'SA7' : '#e377c2',
    'SA8' : '#7f7f7f',
    'SA9' : '#bcbd22',
    'SA10' : '#17becf',
    'SA11' : '#4f6980'
}

def get_paths_in_time_range(catalog, t0, t1, file_duration_sec=65):
    t0 = t0 - pd.to_timedelta(file_duration_sec, unit='s')
    t1 = t1 + pd.to_timedelta(file_duration_sec, unit='s')
    return catalog.iloc[(catalog['dt'] >= t0) & (catalog['dt'] <= t1)]['path'].tolist()


@lru_cache(maxsize=1024)
def load_xr_dataset(path):
    ds = xr.open_dataset(path, decode_timedelta=True)
    ds = ds.isel(sensor_num=0)
    return ds.swap_dims({'sample' : 'time'}).load()


def subset_of_dataset(this_sensor_catalog, x_range, point_threshold, y_offset, show_tick):
    if x_range is None:
        t0 = this_sensor_catalog['dt'][0] 
        t1 = t0 + pd.to_timedelta(5, unit='min')
    else:
        t0 = pd.to_datetime(x_range[0], unit="ms")
        t1 = pd.to_datetime(x_range[1], unit="ms")
    paths = get_paths_in_time_range(this_sensor_catalog, t0, t1)
    plot_title_str = f'SA{this_sensor_catalog["sensor"].values[0]}'
    if len(paths) == 0:
        return hv.Curve(([], []), 'time', 'ADC').opts(ylabel='ADC reading [volts]', hooks=[remove_bokeh_logo])
    multi_ds = [load_xr_dataset(p) for p in paths]
    ds = xr.concat(multi_ds, dim='time', data_vars='all')
    ds = ds.sortby('time')
    
    ds = ds.sel(time=slice(t0, t1))
    curve = hv.Curve((ds['time'], (ds['ADC'] + y_offset)), 'time', 'ADC', label=plot_title_str).opts(ylabel=f'ADC reading [{ds.ADC.attrs['units']}]',
                                                    color=tab10_colors[f'SA{this_sensor_catalog["sensor"].values[0]}'], tools=['xbox_select'],
                                                    visible=show_tick, hooks=[remove_bokeh_logo])
    if ds.ADC.shape[0] > point_threshold:
        return downsample1d(curve, algorithm='lttb', dynamic=False)
    return curve


def make_sensor_dmap(sensor_id, catalog, point_threshold, t0, t1, offset_slider, show_tick):
    this_xrange = RangeX(x_range=(t0, t1))

    sensor_catalog = catalog[catalog['sensor'] == sensor_id].reset_index(drop=True)
    offset_stream = hv.streams.Params(offset_slider, ['value'], rename={'value': 'y_offset'})
    show_tick_stream = hv.streams.Params(show_tick, ['value'], rename={'value': 'show_tick'})
    dmap = hv.DynamicMap(partial(subset_of_dataset,
                                 this_sensor_catalog=sensor_catalog,
                                 point_threshold=point_threshold),
                         streams=[this_xrange, offset_stream, show_tick_stream])
    return dmap.opts(responsive=True, min_height=150, min_width=300, xlim=(t0, t1))


def assemble(view_mode, dt_range, catalog, point_threshold, offset_sliders, show_SA_ticks):
    t0 = pd.to_datetime(dt_range[0])
    t1 = pd.to_datetime(dt_range[1])
    sensor_ids = catalog['sensor'].unique()
    present = [s for s in sensor_ids
               if get_paths_in_time_range(catalog[catalog['sensor'] == s], t0, t1)]
    if not present:
        return pn.pane.Markdown("### No sensors have data in this window")
    dmaps = {s: make_sensor_dmap(s, catalog, point_threshold, t0, t1, offset_sliders[s], show_SA_ticks[s]) for s in present}
    if view_mode == 'overlay':
        return reduce(lambda x, y: x * y, dmaps.values())
    elif view_mode == 'subplot':
        return pn.pane.HoloViews(hv.Layout(list(dmaps.values())).cols(2), sizing_mode='stretch_both')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run dashboard for SA data')
    parser.add_argument('--input-path', '-i', type=str, default='./data_processed', help='Path to the input data directory')
    parser.add_argument('--points-threshold', type=int, default=int(1e5), help='Threshold for downsampling points in the plot')

    args = parser.parse_args()
    all_rawfiles = sorted(glob(f'{args.input_path}/*/sensor_*/processed/*.nc'))
    if len(all_rawfiles) == 0:
            print('no data available!')
            exit()
    data_catalog = pd.DataFrame({'path' : all_rawfiles})
    data_catalog['sensor'] = data_catalog['path'].str.extract(r'SA(\d+)_', expand=False).astype(int)
    ts = data_catalog['path'].str.extract(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})', expand=False)
    data_catalog['dt'] = pd.to_datetime(ts, format='%Y-%m-%d_%H-%M-%S')
    dates_with_data = sorted(pd.unique(data_catalog['dt'].dt.date))
    if len(dates_with_data) == 0:
        print('no data available!')
        exit()
    
    DEFAULT_DAY = data_catalog['dt'].iloc[0].date()
    DEFAULT_T0, DEFAULT_T1 = pd.to_datetime(data_catalog['dt'].iloc[0]), pd.to_datetime(data_catalog['dt'].iloc[1])
    dt_range_input = pn.widgets.DatetimeRangeInput(name='Initial Time Range', value=(DEFAULT_T0, DEFAULT_T1),
                                                      start=data_catalog['dt'].min(), end=data_catalog['dt'].max())

    view_toggle = pn.widgets.RadioButtonGroup(name='View', options={'Subplots' : 'subplot', 'Overlaid' : 'overlay'}, value='subplot')
    confirm = pn.widgets.Button(name='Confirm Selection', button_type='primary')
    offset_sliders = {s : pn.widgets.EditableFloatSlider(name=f'SA{s} Offset', start=-10, end=10, value=0, step=0.01, bar_color=tab10_colors[f'SA{s}'])
                      for s in sorted(data_catalog['sensor'].unique())}
    show_SA_ticks = {s : pn.widgets.Checkbox(name=f'Show SA{s} data', value=True) for s in sorted(data_catalog['sensor'].unique())}
    def build_SA_view(view_mode, _):
        if (dt_range_input.value[1] <= dt_range_input.value[0]):
            return pn.state.notifications.error('Start time must be before end time.', duration=3000)
        if (dt_range_input.value[1] - dt_range_input.value[0]).total_seconds() > 600:
            pn.state.notifications.warning('Time range reset to 10 minutes.', duration=3000)
            dt_range_input.value = (dt_range_input.value[0], dt_range_input.value[0] + pd.to_timedelta(10, unit='min'))
        return assemble(view_mode, dt_range_input.value, data_catalog, args.points_threshold, offset_sliders, show_SA_ticks)

    def build_map_view(_):
        data_cat_in_range = data_catalog[(data_catalog['dt'] >= dt_range_input.value[0]) & (data_catalog['dt'] <= dt_range_input.value[1])]
        sa_locations = pd.DataFrame(columns=['sensor', 'latitude', 'longitude'])
        for sensor_id, group in data_cat_in_range.groupby('sensor'):
            for _, row in group.iterrows():
                ds = xr.open_dataset(row['path'], chunks='auto')
                lat, lon = float(ds.lat.data), float(ds.lon.data)
                if not (np.isnan(lat) or np.isnan(lon)):
                    sa_locations.loc[len(sa_locations)] = [int(sensor_id), lat, lon]
                    break
        sa_locations['sensor'] = sa_locations['sensor'].astype(int)
        sa_locations['color_hex'] = sa_locations['sensor'].apply(lambda x: tab10_colors[f'SA{x}'])
        sa_locations['color'] = sa_locations['color_hex'].apply(lambda x: [int(x[i:i+2], 16) for i in (1, 3, 5)])
        sa_locations['coordinates'] = sa_locations.apply(lambda row: [row['longitude'], row['latitude']], axis=1)
        # Define a layer to display on a map
        layer = pdk.Layer(
            'ScatterplotLayer',
            sa_locations,
            pickable=False,
            opacity=1.0,
            stroked=True,
            filled=True,
            get_position='coordinates',
            get_radius=7,
            radius_units='pixels',
            get_line_width=1,
            line_width_units='pixels',
            get_fill_color='color',
            get_line_color=[0, 0, 0],
        )

        view_state = pdk.ViewState(latitude=np.nanmean(sa_locations['latitude'].values), longitude=np.nanmean(sa_locations['longitude'].values),
                                   zoom=8, bearing=0, pitch=0)

        r = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "{name}\n{address}"},
            map_style=pdk.map_styles.ROAD,
        )
        return r

    
    data_layout = pn.bind(build_SA_view, view_toggle, confirm.param.clicks)
    map_ax = pn.pane.DeckGL(pn.bind(build_map_view, confirm.param.clicks), sizing_mode='stretch_width', height=280)
    sa_customizations = [pn.Row(show_tick, offset_slider) for show_tick, offset_slider in zip(show_SA_ticks.values(), offset_sliders.values())]
    sa_customizations = pn.Column(*sa_customizations, sizing_mode='stretch_both')

    template = pn.template.VanillaTemplate(title='WT-SANTA',
                                            header_background='#e90802',
                                            sidebar=[dt_range_input, confirm, view_toggle, map_ax, sa_customizations],
                                            main=[pn.panel(data_layout, sizing_mode='stretch_both')])
    pn.serve(template)
    # pn.serve(pn.Column(pn.Row(dt_range_input, map_ax, confirm), view_toggle, data_layout, sa_customizations), title='SA Dashboard')


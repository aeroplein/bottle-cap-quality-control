"""Local operator console. Launch via Operatoru-Baslat.cmd."""
import re
from html import escape
from pathlib import Path
from time import monotonic

import streamlit as st
from serial.tools.list_ports import comports
from station import Station, metrics, export
from station_model import DETECTION_MODELS, TYPE_MODEL
from inspection import LIVE_PREVIEW_PORT, DEFECT_LABELS, NO_DEFECT

st.set_page_config(page_title="Cap inspection",layout="wide",page_icon="◉")
st.html(Path(__file__).with_name('station.css'))

@st.cache_resource
def controller():
    return Station()

s=controller()
labels={'ok':'Intact','defect':'Defective','jam':'Jammed','unknown':'Not observed'}
states={'connecting':'Preparing inspection','preview':'Camera check','offline':'Disconnected','loading':'Preparing camera and model','idle':'Select a cap',
        'armed':'Ready for trigger','ready':'Automatic · Waiting for sensor','capture':'Sensor triggered · Capturing frame',
        'processing':'Inspecting image','timeout':'Capture timed out','observe':'Confirm sorting result','error':'Inspection stopped'}

def change_mode():
    if s.running and s.state != 'preview':
        if not s.set_experiment(st.session_state.operating_mode == 'Experiment'):
            st.session_state.operating_mode = 'Experiment' if s.experiment else 'Automatic'
            st.session_state.mode_notice = True

# Use one snapshot for the whole render. Fragments request a full rerun if
# the acquisition thread changes state while the page is being built.
state,active=s.state,s.running
locked=active and state!="preview"

def disconnect_button(key):
    if st.button('Disconnect', key=key, icon=':material/link_off:', width='stretch',
                 disabled=s.stop.is_set(), help='Stop the camera and close the station connection.'):
        s.stop.set()
        st.rerun()

with st.sidebar:
    st.html('<div class="brand">◉ &nbsp; RAMP <small> / 01</small></div>')
    if active:
        disconnect_button('disconnect_sidebar')
        if state=='timeout':
            st.warning('Mode locked. Retry the same cap or disconnect to change mode.')
        elif state in ('armed','capture','processing','observe'):
            st.caption('Mode locked until this pass is complete.')
    if 'operating_mode' not in st.session_state:
        st.session_state.operating_mode = 'Experiment' if not active or state=='preview' or s.experiment else 'Automatic'
    mode=st.radio("Operating mode",["Experiment","Automatic"],horizontal=True,
                  key='operating_mode',on_change=change_mode,
                  disabled=active and state not in ('preview','idle','ready'))
    if st.session_state.pop('mode_notice', False):
        st.warning('Mode could not be changed because a pass started. Try again after it finishes.')
    st.caption("Record the ground truth and observed chute for each cap." if mode=='Experiment' else
               "Each trigger sends a decision. Ground truth and physical outcomes are not recorded.")
    detected_ports=sorted(comports(), key=lambda p: p.device)
    port_descriptions={p.device: p.description for p in detected_ports}
    ports=list(port_descriptions)
    port=st.selectbox('Arduino · 115200 baud',ports,index=None,
                      placeholder='Select or enter a COM port',
                      format_func=lambda device: f'{device} — {port_descriptions[device]}' if device in port_descriptions else device,
                      accept_new_options=True,disabled=locked)
    if not locked:
        st.caption('USB ports can change. Reconnect the Arduino and refresh the list if needed.')
        if not ports:
            st.info('No serial ports found. Connect the Arduino and select Refresh ports.')
    with st.expander('Advanced settings'):
        model=st.selectbox('Defect detection model',DETECTION_MODELS,disabled=locked,
                           format_func=lambda m: m if m==DETECTION_MODELS[0] else m+' (comparison)',
                           help='Decides PASS or FAIL.')
        st.selectbox('Defect type model',[TYPE_MODEL],disabled=True,
                     help='A separate model. Names the defect after a FAIL and does not change the decision.')
        index=st.number_input('Camera index',0,99,1,disabled=active)
        seconds=st.number_input('Capture timeout (s)',1,120,5,disabled=locked)
        st.session_state.setdefault('accept_release_delay_ms', s.accept_release_delay_ms)
        st.number_input(
            'Accept release delay (ms)', min_value=0, max_value=10000,
            step=10, key='accept_release_delay_ms',
            on_change=lambda: setattr(s, 'accept_release_delay_ms', st.session_state.accept_release_delay_ms),
            help='Wait after a PASS decision before sending the Arduino command. Changes apply to the next pass.',
        )
        ok=st.radio('Accept command',['1','0'],horizontal=True,disabled=locked,
                    help='Use 1 for CapSorter. 0 is for legacy boards with reversed command mapping.')
        if ok == '0':
            st.warning('For CapSorter, 0 reverses the accept and reject outlets.')
    if st.button('Camera preview only',width='stretch',disabled=active):
        s.start('PREVIEW',index,model,seconds,False,ok)
        st.rerun()
    if st.button('Start inspection' if state=='preview' else 'Connect',type='primary',width='stretch',disabled=locked):
        if not port or not re.fullmatch(r'COM[1-9]\d*',port.upper()):
            st.error('Select or enter a valid Arduino COM port.')
        else:
            if state=='preview':
                s.start_inspection(port.upper(),model,seconds,mode=='Experiment',ok)
            else:
                s.start(port.upper(),index,model,seconds,mode=='Experiment',ok)
            st.rerun()
    if st.button('Refresh ports',width='stretch',disabled=locked):
        st.rerun()
    st.caption('Change mode between passes. Disconnect to switch cameras or end the session.')
    with st.expander('Experimental and technical tools'):
        page=st.radio('Workspace',['Station','Experiment report','Data collection','File analysis','Model evaluation','Speed measurement'],
                      disabled=active and state!='preview')

def report():
    st.title('Experiment report')
    rows=s.log.rows()
    if not rows:
        st.info('No passes recorded yet.')
        return
    groups=list(dict.fromkeys(r['session'] for r in reversed(rows)))
    session=st.selectbox('Session',groups)
    rows=[r for r in rows if r['session']==session]
    st.caption(f"{rows[0]['triggered_at']}  ·  {rows[0]['model']}")
    first=[r for r in rows if r.get('repeat')==1 and r.get('attempt')==1]
    summary=[dict(group=key,**metrics(data)) for key,data in [('first',first),('all',rows)]]
    st.subheader('First pass and all attempts')
    st.dataframe(summary,hide_index=True)
    st.caption('The first row includes only the first attempt for each cap. The second includes retries and repeat passes. '
               'Model metrics use labeled decisions. Mechanical accuracy compares commands with observed outcomes. End-to-end accuracy compares outcomes with ground truth. '
               'Jams count as failures. Unobserved outcomes are excluded from physical metrics.')
    a,b=st.columns(2)
    a.download_button('Download passes',export(rows),session+'.csv','text/csv')
    b.download_button('Download summary',export(summary),session+'_summary.csv','text/csv')
    st.dataframe(rows,hide_index=True)
    st.caption('Images and records · '+str(s.log.root))

def arm():
    caps=s.log.caps()
    choice=st.selectbox('Physical cap',['New cap',*caps],index=None,placeholder='Select or add a cap ID')
    if not choice:
        return
    if choice=='New cap':
        key=st.text_input('ID marked on cap',placeholder='K001').strip().upper()
        truth=st.radio('Ground truth',['ok','defect'],format_func=labels.get,index=None,horizontal=True)
        kind=st.multiselect('Defect type',[*DEFECT_LABELS.values(),'Other','Uncertain']) if truth=='defect' else []
        kind=', '.join(kind)
        if not re.fullmatch(r'[A-Z0-9][A-Z0-9_.-]{0,47}',key) or not truth or (truth=='defect' and not kind):
            st.caption('Use letters A–Z, digits, periods, underscores or hyphens. Select the label before the pass.')
            return
    else:
        key=choice
        truth,kind=caps[key]
        st.write(labels[truth],kind)
    if st.button('Prepare pass',type='primary',width='stretch'):
        try:
            s.arm(key,truth,kind)
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

@st.fragment(run_every=.6)
def monitor():
    if s.state!=state or s.running!=active:
        st.rerun()
    r=s.last
    if s.error:
        st.error('The station could not continue. Check the camera, Arduino connection and ramp, then reconnect. If a command may have been sent, inspect the ramp before retrying.')
        with st.expander('Technical diagnostics'):
            st.code(s.error)
    if state=='preview':
        from ramp_region import rounded_region
        from time import monotonic
        st.caption('Arduino disconnected. Place a cap at the inspection point.')
        pair=s.feed.latest
        if pair is None or monotonic()-pair[0]>2:
            st.info('Waiting for a new frame.')
        elif (region := rounded_region(pair[1])) and not region[2]:
            st.success('Cap detected. Check that the full rim is visible.')
        else:
            st.warning('Rim unclear. Check framing and lighting. Sensor capture remains enabled during inspection.')
        st.caption('Select the Arduino port and choose Start inspection in the sidebar.')
    if state=='timeout':
        if r.get('blurred_frames'):
            st.error('No sharp frame of the cap before the timeout. No command was sent.')
        elif r.get('frames'):
            st.error(f"Sensor triggered. No complete cap found in {r['frames']} frames. No command was sent.")
        else:
            st.error('Sensor triggered, but no new camera frame arrived. No command was sent.')
        st.write('Check the camera and retry with the same cap, or disconnect to change mode.')
        a,b=st.columns([1,1.5],gap='small')
        if a.button('Retry',type='primary',width='stretch'):
            s.respond(r['pass_id'],'retry')
        if b.button('Disconnect',key='disconnect_timeout',width='stretch'):
            s.respond(r['pass_id'],'cancel')
        st.caption('Disconnect cancels this pass. Reset the Arduino and ramp before reconnecting.')
    elif state=='observe':
        st.write('Where did the cap go?')
        for a,b in [('ok','defect'),('jam','unknown')]:
            for col,k in zip(st.columns(2),(a,b)):
                if col.button(labels[k],width='stretch',key='observed_'+k):
                    s.respond(r['pass_id'],k)
    elif state=='armed' and s.pending:
        st.success(f"{s.pending['cap_id']} · Pass {s.pending['repeat']} · {labels[s.pending['truth']]}")
    elif state=='offline':
        st.caption('Select the port and camera, then connect.')
    r = s.last_decision
    if r.get('decision'):
        verdict = 'FAIL' if r['decision'] == 'defect' else 'PASS'
        detail = ''
        if verdict == 'PASS':
            detail = f'<span class="verdict-type">{NO_DEFECT}</span>'
        elif r.get('defect_type_status'):
            detail = ('<br><small>PREDICTED DEFECT TYPE</small>'
                      '<span class="verdict-type">' + escape(predicted_type_label(r)) + '</span>')
        st.html('<div class="verdict '+r['decision']+'"><small>INSPECTION RESULT</small><br>'+ 
                verdict+detail+'</div>')
        st.caption(f"Inspection {r.get('pass_id', '—')}  ·  Triggered {r.get('triggered_at', '—')}  ·  {r.get('decision_ms',0):.0f} ms")
        if 'servo2_target' in r:
            st.caption(f"Arduino acknowledged target {r['servo2_target']}°. Actual shaft position is not measured.")
        elif r.get('sent'):
            st.caption('Command sent; Arduino target was not confirmed.')
        with st.expander('Decision details'):
            st.write(f"Score {r['score']:.4f}  /  Threshold {r['threshold']:.4f}  ·  Command {r.get('sent','not sent')}")
            if 'surface' in r:
                st.write(f"Surface {r['surface']:.4f}  /  Threshold {r['surface_threshold']:.4f}")
            if 'stain' in r:
                st.write(f"Surface contamination check {r['stain']:.4f}  /  Threshold {r['stain_threshold']:.4f}")
                if r['decision']=='defect' and r['score']<r['threshold']:
                    st.caption('This FAIL came from the surface contamination check. Either value above its threshold is enough.')
        if r.get('crop_method')=='pilot':
            st.warning('Rim unclear. Used the default crop. Check the decision frame.')
    elif s.last.get('state')=='timeout' and not active:
        st.warning('Pass canceled. Reset the ramp before reconnecting.')

def predicted_type_label(row):
    if row.get('decision') == 'ok':
        return NO_DEFECT
    if row.get('defect_type_status') == 'pending':
        return 'Pending…'
    kind = row.get('defect_type')
    if kind == 'unknown':
        return 'Unknown'
    if kind:
        return DEFECT_LABELS.get(kind, kind)
    return 'Unavailable' if row.get('defect_type_status') else '—'


@st.fragment(run_every=2)
def history():
    rows=[r for r in s.log.rows() if r['session']==s.session]
    stats=metrics(rows)
    for col,title,value in zip(st.columns(5),['Inspection attempts','Model PASS','Model FAIL','Retries','Observed outcomes'],
        [len(rows),sum(r.get('decision')=='ok' for r in rows),sum(r.get('decision')=='defect' for r in rows),
         sum((r.get('attempt') or 0)>1 for r in rows),sum(r.get('observed') in ('ok','defect','jam') for r in rows)]):
        col.metric(title,value)
    st.caption(f"Attempts include retries; {stats['timeouts']} timed out. Observed outcomes are operator-recorded, not sensor-verified.")
    if rows:
        st.dataframe([{'Time':r['triggered_at'][11:19],'Cap':r.get('cap_id','—'),'Pass':r.get('repeat'),
                       'Attempt':r.get('attempt'),'Label':labels.get(r.get('truth'),'—'),
                       'Decision':{'ok':'PASS','defect':'FAIL'}.get(r.get('decision'),r['state']),'Outcome':labels.get(r.get('observed'),'—'),
                       'Predicted defect type':predicted_type_label(r),
                       'Time (ms)':r.get('decision_ms',r.get('capture_ms'))} for r in rows[-6:][::-1]],
                     hide_index=True,width='stretch')

@st.fragment(run_every=1)
def station_indicators():
    pair = s.feed.latest if s.feed else None
    camera = 'Live frame received' if active and pair and monotonic()-pair[0] <= 2 else ('Waiting for frame' if active else 'Disconnected')
    connected = active and state in ('idle','armed','ready','capture','processing','timeout','observe')
    arduino = 'Connected' if connected else ('Connecting' if active and state in ('loading','connecting') and getattr(s,'port',None) != 'PREVIEW' else 'Not connected')
    sensor = 'Trigger received' if state == 'capture' else 'Health unknown'
    for col, name, value in zip(st.columns(4), ['Station','Camera','Arduino','Sensor'],
                                [states[state],camera,arduino,sensor]):
        col.markdown(f'<div class="status-card"><span>{escape(name)}</span><strong>{escape(value)}</strong></div>', unsafe_allow_html=True)

def model_cards():
    for col, name, value in zip(st.columns(2), ['Defect detection model · decides PASS / FAIL','Defect type model · names the defect'],
                                [s.model if active else model,TYPE_MODEL]):
        col.markdown(f'<div class="status-card"><span>{escape(name)}</span><strong>{escape(value)}</strong></div>', unsafe_allow_html=True)

@st.fragment(run_every=1)
def decision_frame():
    r = s.last_decision
    st.subheader('Last inspected frame')
    path = s.log.root / r['image'] if r.get('image') else None
    if path and path.is_file():
        st.image(str(path), caption=f"Inspection {r.get('pass_id', '—')} · {r.get('triggered_at', '—')}")
    else:
        st.caption('A frame will appear after an inspection completes.')
        return
    heat = s.log.root / r['heatmap'] if r.get('heatmap') else None
    if heat and heat.is_file():
        st.subheader('Defect heatmap')
        source = 'Defect type model' if 'stain' in r else 'Surface model only'
        st.image(str(heat), caption=source+'. Yellow to red: stronger response. '
                 'Only the area inside the white outline is scored.')
        if 'stain' in r:
            st.caption('Shows where the type model sees the defect. PASS or FAIL comes from the detection model.')
        elif 'surface' not in r:
            st.caption('For viewing only: in ResNet18 mode this map does not affect the decision.')
        elif r['surface'] < r['surface_threshold']:
            st.caption('The surface score is below its threshold for this frame.')
            if r['decision'] == 'defect':
                st.caption('This FAIL came from ResNet18, which does not locate the defect.')
    else:
        st.caption('PASS: no defect map is drawn.' if r['decision']=='ok' and 'stain' in r else 'No heatmap for this frame.')

@st.fragment(run_every=1)
def watch_state():
    if s.running!=active or s.state!=state:
        st.rerun()
if page!='Station' and active:
    watch_state()
if active and state!='preview':
    page='Station'
if active and state=='preview' and page!='Data collection':
    page='Station'
if page=='Station':
    if active:
        heading, controls = st.columns([2,1],vertical_alignment='center')
        with controls:
            disconnect_button('disconnect_header')
        with heading:
            status = 'Camera preview' if s.port=='PREVIEW' else f'{s.port} · {"Experiment" if s.experiment else "Automatic"}'
            st.html('<div class="eyebrow">'+escape(status)+'</div>')
            st.title('Cap inspection')
    else:
        st.html('<div class="eyebrow">QUALITY CONTROL</div>')
        st.title('Cap inspection')
    station_indicators()
    model_cards()
    left,right=st.columns([1.55,1],gap='large')
    with left:
        st.subheader('Live camera')
        if active and state!="loading":
            st.html(f'<img class="camera" alt="Starting camera" src="http://127.0.0.1:{LIVE_PREVIEW_PORT}/camera.mjpg?v={s.session}">')
        elif active:
            st.info('Loading camera and model…')
        else:
            st.html('<div class="empty"><b>◎</b>Camera disconnected</div>')
        st.caption(f"{s.port} · Camera {s.index} · {s.session}" if active else 'Local station · Connect to see the live feed')
        decision_frame()
    with right:
        st.caption('CURRENT INSPECTION STATE')
        st.subheader(states[state])
        if state=='idle':
            arm()
        monitor()
    history()
elif page=='Experiment report':
    report()
else:
    import app
    if page=='Data collection':
        if state=='preview':
            app.collection_panel()
        else:
            st.info('Select Camera preview only to collect images.')
    elif page=='Speed measurement':
        app.performance_panel()
    elif page=='File analysis':
        st.html(Path(app.PROJECT / 'dashboard.css'))
        app.operator_panel(app.inspection_service())
    else:
        app.show_evaluation(app.inspection_service())

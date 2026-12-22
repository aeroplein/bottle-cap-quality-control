"""Local operator console. Launch via Operatoru-Baslat.cmd."""
import re
from html import escape
from pathlib import Path

import streamlit as st
from serial.tools.list_ports import comports
from station import Station, metrics, export
from station_model import MODELS
from inspection import LIVE_PREVIEW_PORT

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
    model=st.selectbox("Inspection model",MODELS,disabled=locked)
    if model==MODELS[2]:
        st.warning('This legacy model rejected every pilot image.')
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
    index=st.number_input('Camera index',0,99,1,disabled=active)
    seconds=st.number_input('Capture timeout (s)',1,120,5,disabled=locked)
    st.session_state.setdefault('accept_release_delay_ms', s.accept_release_delay_ms)
    st.number_input(
        'Accept release delay (ms)', min_value=0, max_value=10000,
        step=10, key='accept_release_delay_ms',
        on_change=lambda: setattr(s, 'accept_release_delay_ms', st.session_state.accept_release_delay_ms),
        help='Wait after an Intact decision before sending the Arduino command. Changes apply to the next pass.',
    )
    ok=st.radio('Accept command',['1','0'],horizontal=True,disabled=locked,
                help='CapSorter için 1 seçin. 0 yalnızca ters komut kullanan eski kartlar içindir.')
    if ok == '0':
        st.warning('CapSorter ile 0 seçimi sağlam ve kusurlu çıkışlarını ters çevirir.')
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
        kind=st.multiselect('Defect type',['Dent','Stain','Scratch','Other','Uncertain']) if truth=='defect' else []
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
        st.error(s.error)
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
    r = s.last_decision or r
    if r.get('decision'):
        verdict = 'Kusurlu' if r['decision'] == 'defect' else 'Sağlam'
        detail = ''
        if r.get('defect_type_status'):
            detail = '<br><small>Tahmini kusur türü</small><br>' + escape(predicted_type_label(r))
        st.html('<div class="verdict '+r['decision']+'"><small>SON TAMAMLANAN KARAR</small><br>'+
                verdict+detail+'</div>')
        st.caption(f"{r.get('cap_id','Automatic')}  ·  {r.get('decision_ms',0):.0f} ms  ·  Command {r.get('sent','not sent')}")
        if 'servo2_target' in r:
            channel = 'Sol' if r['sent'] == '1' else 'Sağ'
            st.write(f"Arduino D10 hedefi {r['servo2_target']}° · Hedef kanal {channel}")
            st.caption('Arduino komutu aldı. Mil konumu ölçülmüyor.')
        elif r.get('sent'):
            st.caption('Komut gönderildi. Arduino D10 hedefi doğrulanamadı.')
        st.write(f"Score {r['score']:.4f}  /  Threshold {r['threshold']:.4f}")
        if 'surface' in r:
            st.write(f"Surface {r['surface']:.4f}  /  Threshold {r['surface_threshold']:.4f}")
        if r.get('crop_method')=='pilot':
            st.warning('Rim unclear. Used the default crop. Check the decision frame.')
        if r.get('image'):
            with st.expander('Decision frame'):
                st.image(str(s.log.root/r['image']))
                if r.get('crop_box'):
                    from PIL import Image
                    with Image.open(s.log.root/r['image']) as frame:
                        st.image(frame.crop(r['crop_box']), caption='ResNet18 input region')
    elif r.get('state')=='timeout' and not active:
        st.warning('Pass canceled. Reset the ramp before reconnecting.')

def predicted_type_label(row):
    if row.get('defect_type_status') == 'pending':
        return 'Belirleniyor…'
    kind = row.get('defect_type')
    if kind == 'unknown':
        return 'Tür belirsiz'
    if kind:
        return {'AK': 'Yüzey çukuru', 'HS': 'Çizik', 'ZW': 'Yüzey kirlenmesi'}.get(kind, kind)
    return 'Tür belirlenemedi' if row.get('defect_type_status') else '—'


@st.fragment(run_every=2)
def history():
    rows=[r for r in s.log.rows() if r['session']==s.session]
    stats=metrics(rows)
    for col,title,value in zip(st.columns(4),['Attempts','Accepted','Rejected','Timeouts'],
        [len(rows),sum(r.get('decision')=='ok' for r in rows),sum(r.get('decision')=='defect' for r in rows),stats['timeouts']]):
        col.metric(title,value)
    if rows:
        st.dataframe([{'Time':r['triggered_at'][11:19],'Cap':r.get('cap_id','—'),'Pass':r.get('repeat'),
                       'Attempt':r.get('attempt'),'Label':labels.get(r.get('truth'),'—'),
                       'Decision':labels.get(r.get('decision'),r['state']),'Outcome':labels.get(r.get('observed'),'—'),
                       'Predicted defect type':predicted_type_label(r),
                       'Time (ms)':r.get('decision_ms',r.get('capture_ms'))} for r in rows[-6:][::-1]],
                     hide_index=True,width='stretch')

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
            st.html('<div class="eyebrow">'+escape(status)+' &nbsp; / &nbsp; '+escape(s.model)+'</div>')
            st.title('Cap inspection')
    else:
        st.html('<div class="eyebrow">QUALITY CONTROL &nbsp; / &nbsp; '+escape(model)+'</div>')
        st.title('Cap inspection')
    left,right=st.columns([1.55,1],gap='large')
    with left:
        if active and state!="loading":
            st.html(f'<img class="camera" alt="Starting camera" src="http://127.0.0.1:{LIVE_PREVIEW_PORT}/camera.mjpg?v={s.session}">')
        elif active:
            st.info('Loading camera and model…')
        else:
            st.html('<div class="empty"><b>◎</b>Camera disconnected</div>')
        st.caption(f"{s.port} · Camera {s.index} · {s.session}" if active else 'Local station · Connect to see the live feed')
    with right:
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

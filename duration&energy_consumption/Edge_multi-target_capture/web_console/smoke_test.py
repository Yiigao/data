import sys,types,tempfile,os,importlib.util,json
from pathlib import Path

def module(name,**values):
    m=types.ModuleType(name);m.__dict__.update(values);sys.modules[name]=m;return m
class App:
    def __init__(self,*a,**k): pass
    def mount(self,*a,**k): pass
    def get(self,*a,**k): return lambda f:f
    post=get
    on_event=get
class HTTPError(Exception):
    def __init__(self,status,detail): self.status_code=status
class Base:
    def __init__(self,**kw): self.__dict__.update(kw)
    def model_dump(self): return {k:getattr(self,k) for k in self.__annotations__}
module('fastapi',FastAPI=App,HTTPException=HTTPError)
module('fastapi.responses',FileResponse=lambda *a,**k:None,Response=lambda *a,**k:None)
module('fastapi.staticfiles',StaticFiles=lambda *a,**k:None)
module('pydantic',BaseModel=Base,AliasChoices=lambda *args:args,Field=lambda default=None,**k:default)
module('requests',post=lambda *a,**k:types.SimpleNamespace(raise_for_status=lambda:None,content=json.dumps({'coords':[[10,20,2],[1,2,1]]}).encode('utf8')))
sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent.parent))
os.environ['PTZ_TASK_ROOT']=tempfile.mkdtemp()
spec=importlib.util.spec_from_file_location('console',sys.argv[1]);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
module('cv2',imread=lambda p:types.SimpleNamespace(shape=(1440,2560,3)),imwrite=lambda *a:True,rectangle=lambda *a:None,putText=lambda *a:None,FONT_HERSHEY_SIMPLEX=0)
model=module('static_cap',CAMERA_Z_MAX=23,build_start_target=lambda p:{'centroid':list(p),'cross_sections':[]},detect_and_save_yolo=lambda *a:[],build_planner_json_only=lambda **k:({}, {'targets':[]},{}),generate_new_path_without_start=lambda p,i:p)
positions=[]
info=types.SimpleNamespace(gotopos_sdk_sync_e=lambda d,p: positions.append(p) or True,focus_sdk=lambda *a:None)
module('camera_contol',get_camera_info=info)
module('utils',oth=types.SimpleNamespace(format_coordinates=lambda p:p))
count_inputs=[]
module('utils.spherical_count_geodesic_new',solve_pt_for_image_new=lambda *args:count_inputs.append(args) or [[1]],dedup_spherical_mutual_best_by_image=lambda t,tau,**kw:([0],{'39':{}},{'C':1,'per_class_count':{'39':1}}))
a.get_camera=lambda:object()
a.metadata=lambda d:([1,2,1],{'x':50,'y':30})
a.capture=lambda d,p:p.write_bytes(b'test')
def task(i):
    for f in ('wide','detail','count'): (a.DATA/i/f).mkdir(parents=True)
    return dict(id=i,status='running',stage='init',captures=[],planned_ptz=[],completed=0)
def execute(t,p):
    assert a.camera_lock.acquire(False)
    a.run(t,p)
    assert not a.camera_lock.locked()
p=a.Params(count_enabled=True)
t=task('empty');execute(t,p)
assert t['status']=='completed' and t['count']['C']==0 and t['restored']
model.detect_and_save_yolo=lambda *args:[{'xyxy':[0,0,5,5],'cls':39,'conf':.8}]
t=task('count');execute(t,p)
assert t['status']=='completed' and len(t['captures'])==1 and t['count']['C']==1
assert count_inputs[0][0]==t['captures'][0]['ptz']
assert count_inputs[0][1]==t['captures'][0]['viewing_angle_dict']
assert '/detail/' in count_inputs[0][2].replace('\\','/')
assert (a.DATA/'count'/'count'/'summary.json').is_file()
model.build_planner_json_only=lambda **k:(_ for _ in ()).throw(RuntimeError('planner failure'))
t=task('failure');execute(t,p)
assert t['status']=='failed' and t['error']=='planner failure' and t['restored']
a.camera_lock.acquire()
try:
    try: a.start(p);raise AssertionError('must reject busy task')
    except HTTPError as e: assert e.status_code==409
finally: a.camera_lock.release()
t=task('restart');a.save(t);a.recover()
assert json.loads((a.DATA/'restart'/'task.json').read_text(encoding='utf8'))['status']=='interrupted'
print('PASS: empty result, per-image PTZ counting, failure restoration, lock release, busy rejection, restart recovery')

from web_console.route import capture_path_from_cycle
S=[1,2,1]; A=[10,20,2]; B=[30,40,3]
for cycle in ([S,A,B],[A,S,B],[S,A,B,S],[A,S,B,A]):
    expected=[B,A] if cycle[0]==A else [A,B]
    assert capture_path_from_cycle(cycle,S)==expected
assert capture_path_from_cycle([[361,2,1],A],S)==[A]
for cycle in ([A,B],[S,A,S,B],[]):
    try: capture_path_from_cycle(cycle,S);raise AssertionError('invalid cycle accepted')
    except ValueError: pass
print('PASS: start in middle, closed cycle, angle wrapping, missing/duplicate start rejection')

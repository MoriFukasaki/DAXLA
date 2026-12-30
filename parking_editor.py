"""Loopback-only, token-protected one-time parking editor. No cloud service."""
import json
import secrets
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from minimap import validate, save_json

HTML = r"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>Đánh dấu ô đỗ một lần</title>
<style>body{background:#162025;color:#edf3f5;font:16px system-ui;margin:24px}button,select,input{padding:9px;margin:4px;background:#263940;color:white;border:1px solid #617681;border-radius:5px}canvas{width:100%;max-width:1500px;background:#000;cursor:crosshair}p{max-width:1150px;line-height:1.5}#slots{display:flex;flex-wrap:wrap}.slot{border:1px solid #617681;padding:7px;margin:4px}strong{color:#c8f387}</style>
<h1>Đánh dấu bãi đỗ một lần</h1>
<p>Đây là sơ đồ từ panorama, chưa phải bản đồ đo đạc. Vẽ đường bao từng ô đỗ (ít nhất 3 điểm, đa giác lồi), bấm <strong>Hoàn tất vùng</strong>. Chỉ xác nhận những ô có thật. Chọn “nhìn rõ” nếu camera quan sát được toàn vùng cần kiểm tra; ô bị cây che nên giữ chưa xác định. Không thấy xe chưa chứng minh ô trống.</p>
<select id="mode"><option value="slot">Vẽ ô đỗ</option><option value="ground">Căn mặt sân: 4 góc TL → TR → BR → BL</option></select>
<button id="undo">Bỏ điểm cuối</button><button id="finish">Hoàn tất vùng</button><button id="cancel">Hủy vùng đang vẽ</button><button id="groundclear">Bỏ căn mặt sân</button>
<button id="save">Lưu cấu hình</button><button id="run">Lưu và tạo video minimap</button><span id="msg"></span><br>
<canvas id="canvas"></canvas><h2>Xem trước sơ đồ phẳng</h2><canvas id="layout" width="600" height="380" style="max-width:600px;background:white"></canvas><p>Màu xám ở đây là bản xem trước cấu hình. Khi xử lý video, máy mới cập nhật xanh/hồng theo dữ liệu.</p><h2>Ô đã đánh dấu và vị trí trên sơ đồ</h2><p>Với sơ đồ chuẩn của chủ bãi, danh sách ô và vị trí trên map được khóa. Dùng Căn lại ô trên ảnh để chỉnh vùng tương ứng trong video; khoảng cây không thể biến thành ô đỗ.</p><div id="slots"></div>
<p>Sơ đồ mới dùng hàng/cột để xếp ô chữ nhật. Căn mặt sân bốn điểm là tùy chọn cũ, không điều khiển sơ đồ này. Vị trí chấm được ánh xạ trong các vùng nguồn đã liên kết; quan sát ngoài phạm vi liên kết không được đoán vị trí. Nếu đổi camera hoặc crop, phải kiểm tra vùng đánh dấu lại.</p>
<script>
let config,points=[],activeSlot=null,image=new Image();const token=new URLSearchParams(location.search).get('token');const url=p=>p+'?token='+encodeURIComponent(token);const c=document.querySelector('canvas'),ctx=c.getContext('2d'),msg=document.querySelector('#msg');
function line(ps,color,label){if(!ps||!ps.length)return;ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();ps.forEach((p,i)=>i?ctx.lineTo(p[0]*c.width,p[1]*c.height):ctx.moveTo(p[0]*c.width,p[1]*c.height));if(ps.length>2)ctx.closePath();ctx.stroke();ps.forEach(p=>{ctx.fillStyle=color;ctx.fillRect(p[0]*c.width-3,p[1]*c.height-3,6,6)});if(label){ctx.font='16px sans-serif';ctx.fillStyle=color;ctx.fillText(label,ps[0][0]*c.width,ps[0][1]*c.height-5)}}
function draw(){ctx.drawImage(image,0,0,c.width,c.height);config.slots.forEach(s=>line(s.polygon,s.confirmed?'#a9f787':'#ffcc70',s.id+(s.confirmed?'':' (nháp)')));(config.forbiddenZones??[]).forEach(z=>line(z.polygon,'#ff7956',z.id));if(config.ground)line(config.ground,'#54cfff','mặt sân');line(points,'#ff87ce','đang vẽ');layout()}
function layout(){
 const canvas=document.querySelector('#layout');const [width,height]=config.mapPanelSize??[600,380];canvas.width=width;canvas.height=height;canvas.style.maxWidth=width+'px';const g=canvas.getContext('2d'),aw=width,ah=height-120;
 g.fillStyle='white';g.fillRect(0,0,width,height);g.fillStyle='#333';g.font='18px sans-serif';g.fillText('Sơ đồ ô hợp lệ — '+config.slots.length+' ô',12,28);
 for(const area of config.nonParkingAreas??[]){const [x1,y1,x2,y2]=area.mapRect;g.fillStyle='#9ab49a';g.fillRect(x1*aw,60+y1*ah,(x2-x1)*aw,(y2-y1)*ah);g.fillStyle='#345034';g.font='10px sans-serif';g.fillText('CÂY',x1*aw+2,60+(y1+y2)*ah/2)}
 const slots=config.slots,rows=Math.max(0,...slots.map(s=>s.mapRow??0))+1,gap=Math.min(38,200/rows),ch=(248-gap*(rows-1))/rows;
 slots.forEach((s,i)=>{const row=s.mapRow??0,col=s.mapColumn??i,columns=Math.max(...slots.map((t,j)=>(t.mapRow??0)===row?(t.mapColumn??j):-1))+1;let x=12+576*col/columns,y=66+row*(ch+gap),w=576/columns,h=ch;
 if(s.mapSpan){x=12+576*s.mapSpan[0];w=576*(s.mapSpan[1]-s.mapSpan[0])}if(s.mapRect){const [x1,y1,x2,y2]=s.mapRect;x=x1*aw;y=60+y1*ah;w=(x2-x1)*aw;h=(y2-y1)*ah}
 g.fillStyle='#dedce0';g.fillRect(x,y,w,h);g.strokeStyle='#303030';g.lineWidth=2;g.strokeRect(x,y,w,h);g.fillStyle='#303030';g.font='12px sans-serif';g.fillText(s.id+(!s.mappingAvailable?'?':''),x+3,y+h/2)});
}
function list(){const div=document.querySelector('#slots');div.replaceChildren();config.slots.forEach((s,i)=>{const box=document.createElement('div');box.className='slot';const name=document.createElement('input');name.value=s.id;name.size=6;name.disabled=!!config.layoutAuthoritative;name.onchange=()=>{s.id=name.value.trim();draw()};box.append(name);for(const [key,text]of [['mapRow','Hàng'],['mapColumn','Cột']]){const label=document.createElement('label');label.textContent=text;const input=document.createElement('input');input.type='number';input.disabled=!!config.layoutAuthoritative;input.min='1';input.max='50';input.style.width='55px';input.value=(s[key]??(key==='mapRow'?0:i))+1;input.onchange=()=>{s[key]=Number(input.value)-1;if(key==='mapColumn')delete s.mapSpan;layout()};label.append(input);box.append(label)}for(const [key,text]of [['confirmed','Xác nhận ô đúng'],['visible','Nhìn rõ']]){const label=document.createElement('label'),input=document.createElement('input');input.type='checkbox';input.checked=s[key];input.onchange=()=>{if(!s.mappingAvailable){input.checked=false;msg.textContent='Cần căn lại vùng ô trên ảnh trước';return}s[key]=input.checked;if(key==='confirmed')s.mappingReviewed=input.checked;draw()};label.append(input,document.createTextNode(text));box.append(label)}const del=document.createElement('button');del.textContent='Xóa ô';del.disabled=!!config.layoutAuthoritative;del.onclick=()=>{config.slots.splice(i,1);list();draw()};box.append(del);const remap=document.createElement('button');remap.textContent='Căn lại ô trên ảnh';remap.onclick=()=>{activeSlot=s;points=[];document.querySelector('#mode').value='slot';msg.textContent='Bấm các góc cho ô '+s.id+' rồi Hoàn tất vùng';draw()};box.append(remap);div.append(box)})}
c.onclick=e=>{const r=c.getBoundingClientRect();points.push([(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]);draw()};document.querySelector('#undo').onclick=()=>{points.pop();draw()};document.querySelector('#cancel').onclick=()=>{points=[];draw()};document.querySelector('#groundclear').onclick=()=>{config.ground=null;draw()};
document.querySelector('#finish').onclick=()=>{if(document.querySelector('#mode').value==='ground'){if(points.length!==4){msg.textContent='Cần đúng 4 điểm';return}config.ground=points}else{if(points.length<3){msg.textContent='Cần ít nhất 3 điểm';return}if(activeSlot){activeSlot.polygon=points;activeSlot.mappingAvailable=true;activeSlot.confirmed=false;activeSlot.mappingReviewed=false;activeSlot.visible=false;activeSlot=null;points=[];msg.textContent='Đã căn lại vùng. Kiểm tra và xác nhận ô đúng.';list();draw();return}if(config.layoutAuthoritative){msg.textContent='Sơ đồ ô hợp lệ được cố định. Chọn Căn lại ô trên ảnh cho ô cần sửa.';return}let n=1;while(config.slots.some(s=>s.id==='P'+String(n).padStart(2,'0')))n++;config.slots.push({id:'P'+String(n).padStart(2,'0'),polygon:points,confirmed:false,visible:false,mapRow:0,mapColumn:Math.max(-1,...config.slots.filter(s=>(s.mapRow??0)===0).map((s,i)=>s.mapColumn??i))+1})}points=[];msg.textContent='Đã thêm vùng. Kiểm tra trước khi lưu.';list();draw()};
async function save(){if(points.length){msg.textContent='Hoàn tất hoặc hủy vùng đang vẽ trước';return false}const r=await fetch(url('/config'),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(config)});msg.textContent=await r.text();return r.ok}
document.querySelector('#save').onclick=save;
document.querySelector('#run').onclick=async()=>{if(!await save())return;const r=await fetch(url('/render'),{method:'POST'});if(!r.ok){msg.textContent=await r.text();return}msg.textContent='Đang tạo video, giữ terminal mở...';const timer=setInterval(async()=>{try{const job=await(await fetch(url('/job'))).json();msg.textContent=job.status==='done'?'Đã xong: '+job.output:job.status==='failed'?'Lỗi: '+job.error:'Đang tạo video, giữ terminal mở...';if(job.status!=='running')clearInterval(timer)}catch(e){clearInterval(timer);msg.textContent='Mất kết nối công cụ. Kiểm tra terminal.'}},1500)};
(async()=>{config=await(await fetch(url('/config'))).json();c.width=config.size[0];c.height=config.size[1];image.onload=()=>{draw();list()};image.src=url('/reference')})();
</script></html>"""


def serve(path):
    path = Path(path).resolve()
    original = validate(json.loads(path.read_text(encoding='utf-8')))
    # Reference paths always come from local configuration, never from browser edits.
    reference = (path.parent / original['reference']).resolve()
    if not reference.is_relative_to(path.parent):
        raise ValueError('Reference must be inside configuration directory')
    token = secrets.token_urlsafe(32)
    job = {'status': 'idle'}
    class Handler(BaseHTTPRequestHandler):
        def authorized(self):
            request = urlparse(self.path)
            valid = secrets.compare_digest(parse_qs(request.query).get('token',[''])[0],token)
            # Prevent cross-origin and DNS-rebinding writes.
            valid = valid and self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'
            origin = self.headers.get('Origin')
            return valid and (not origin or origin == f'http://127.0.0.1:{self.server.server_port}'),request.path
        def reply(self,status,body,kind='text/plain; charset=utf-8'):
            if isinstance(body,str):body=body.encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            valid,route=self.authorized()
            if not valid:return self.reply(403,'Forbidden')
            if route=='/':return self.reply(200,HTML,'text/html; charset=utf-8')
            if route=='/config':return self.reply(200,path.read_bytes(),'application/json')
            if route=='/job':return self.reply(200,json.dumps(job),'application/json')
            if route=='/reference':return self.reply(200,reference.read_bytes(),'image/jpeg')
            self.reply(404,'Not found')
        def do_POST(self):
            valid,route=self.authorized()
            if not valid or route not in ('/config','/render'):return self.reply(403,'Forbidden')
            if route=='/render':
                if job['status']=='running':return self.reply(409,'A render is already running')
                video=original.get('videoPath');detections=original.get('detectionsPath')
                if not video or not detections or not Path(video).is_file() or not Path(detections).is_file():
                    return self.reply(400,'No detection CSV next to source panorama. Run AutoBoxes with --parking-config first.')
                output=path.parent/('result-'+uuid.uuid4().hex[:10])
                job.clear();job.update(status='running',output=str(output))
                def work():
                    from minimap import render
                    try:
                        render(video,detections,path,output,original.get('allowLegacyCsv',False),seconds=original.get('previewSeconds'))
                        job['status']='done'
                    except Exception as exc:job.update(status='failed',error=str(exc))
                threading.Thread(target=work).start()
                return self.reply(202,'Rendering')
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<1024*1024:raise ValueError('Invalid request size')
                updated=validate(json.loads(self.rfile.read(length)))
                for key in ('size','videoSha256','reference','version','videoPath','detectionsPath','allowLegacyCsv','previewSeconds','requireTemporalDetections','layoutAuthoritative','diagramSize','nonParkingAreas'):
                    if updated.get(key)!=original.get(key):raise ValueError('Reference metadata is read-only')
                if original.get('layoutAuthoritative'):
                    expected={s['id']:(s.get('mapRect'),s.get('mapRow'),s.get('mapColumn')) for s in original['slots']}
                    actual={s['id']:(s.get('mapRect'),s.get('mapRow'),s.get('mapColumn')) for s in updated['slots']}
                    if actual!=expected:raise ValueError('Owner-approved bay inventory and layout are locked; only camera geometry can be edited')
                save_json(path,updated);self.reply(200,'Đã lưu. Có thể đóng trình duyệt; Ctrl+C tại terminal để dừng công cụ.')
            except (ValueError,KeyError,TypeError) as exc:self.reply(400,str(exc))
        def log_message(self,*args):pass  # Do not print access token URLs in logs.
    server=HTTPServer(('127.0.0.1',0),Handler)
    print('Local parking editor opened. Save then Ctrl+C to stop.',flush=True)
    webbrowser.open(f'http://127.0.0.1:{server.server_port}/?token={token}')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

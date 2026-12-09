const $ = id => document.getElementById(id);
let courses = {}, selected = null, session = null, human = null, model = null;
let modelFrame = 0, modelTick = null, driveTick = null, busy = false, result = null;
const keys = { gas: false, brake: false };

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
  };
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
  return response.json();
}
function metric(id, frame) {
  if (!frame) return;
  $(id).innerHTML = `<span>Distance <b>${frame.distance.toFixed(1)} m</b></span><span>Time <b>${frame.seconds.toFixed(1)} s</b></span><span>Score <b>${frame.score.toFixed(0)}</b></span>`;
}
function draw(id, frame, color) {
  const canvas = $(id), ctx = canvas.getContext('2d'), W = canvas.width, H = canvas.height;
  const sky = ctx.createLinearGradient(0, 0, 0, H);
  sky.addColorStop(0, '#27485b'); sky.addColorStop(1, '#173342');
  ctx.fillStyle = sky; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = '#31536a';
  for (let layer = 0; layer < 3; layer++) {
    ctx.beginPath(); ctx.moveTo(0, H);
    for (let x = 0; x <= W; x += 12)
      ctx.lineTo(x, H * (.61 + layer * .12) + Math.sin(x * .007 + layer) * 15 + Math.sin(x * .018 + layer * 3) * 6);
    ctx.lineTo(W, H); ctx.fill();
  }
  if (!frame) { ctx.fillStyle = '#b2c7cb'; ctx.font = '23px sans-serif'; ctx.fillText('Select a course to begin', 38, 68); return; }
  const terrain = frame.terrain, left = terrain[0][0], right = terrain[terrain.length - 1][0];
  const sx = x => (x - left) / (right - left) * W;
  const base = frame.y + 4.4, scale = W / (right - left);
  const sy = y => (base - y) * scale;
  ctx.beginPath(); ctx.moveTo(0, H);
  for (const [x, y] of terrain) ctx.lineTo(sx(x), sy(y));
  ctx.lineTo(W, H); ctx.closePath();
  const ground = ctx.createLinearGradient(0, 110, 0, H);
  ground.addColorStop(0, '#5a765c'); ground.addColorStop(1, '#263d39');
  ctx.fillStyle = ground; ctx.fill();
  ctx.beginPath();
  terrain.forEach(([x, y], i) => i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y)));
  ctx.strokeStyle = '#c2df95'; ctx.lineWidth = 4; ctx.stroke();
  const finishX = sx(frame.finish_distance);
  if (finishX >= 0 && finishX <= W) {
    ctx.strokeStyle = '#f1f1dc'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(finishX, 0); ctx.lineTo(finishX, H); ctx.stroke();
    ctx.font = 'bold 15px sans-serif'; ctx.fillStyle = '#fff'; ctx.fillText('FINISH', finishX + 8, 32);
  }
  const vx = sx(frame.x), vy = sy(frame.y), a = -frame.theta;
  ctx.save(); ctx.translate(vx, vy); ctx.rotate(a);
  ctx.fillStyle = color; ctx.beginPath(); ctx.roundRect(-27, -11, 54, 19, 5); ctx.fill();
  ctx.fillStyle = '#dce8eb'; ctx.beginPath(); ctx.moveTo(-9, -11); ctx.lineTo(2, -25); ctx.lineTo(21, -11); ctx.closePath(); ctx.fill();
  for (const wx of [-19, 19]) {
    ctx.fillStyle = '#1c2930'; ctx.beginPath(); ctx.arc(wx, 13, 10, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#cbd7d9'; ctx.lineWidth = 3; ctx.stroke();
  }
  ctx.restore();
  ctx.fillStyle = 'rgba(13,28,37,.7)'; ctx.fillRect(18, 18, 190, 51);
  ctx.fillStyle = '#fff'; ctx.font = 'bold 17px sans-serif'; ctx.fillText(`${(frame.vx).toFixed(1)} m/s`, 30, 40);
  ctx.fillStyle = '#c5eb7b'; ctx.fillRect(30, 51, Math.max(0, frame.fuel) * 160, 6);
}
function render() {
  draw('human-canvas', human, '#ffad72');
  const frame = model && model.frames[Math.min(modelFrame, model.frames.length - 1)];
  draw('model-canvas', frame, '#c4eb78');
  metric('human-metrics', human); metric('model-metrics', frame);
}
function stopTimers() {
  if (modelTick) clearInterval(modelTick);
  if (driveTick) clearInterval(driveTick);
  modelTick = driveTick = null;
}
async function start(courseId) {
  stopTimers(); selected = courseId; session = null; result = null;
  $('verdict').className = 'verdict'; $('verdict').textContent = 'Loading the course and model replay…';
  document.querySelectorAll('.course').forEach(el => el.classList.toggle('active', el.dataset.id === courseId));
  try {
    const data = await api('/api/start', { course_id: courseId });
    session = data.session_id; human = data.human; model = data.model; modelFrame = 0;
    $('restart').disabled = false;
    $('model-status').textContent = 'Replay running';
    $('human-status').textContent = 'Ready';
    $('verdict').textContent = 'Press accelerate when you are ready. Your timer starts with your first action.';
    render();
    modelTick = setInterval(() => {
      if (modelFrame < model.frames.length - 1) modelFrame++;
      if (modelFrame === model.frames.length - 1) {
        $('model-status').textContent = model.result.success ? 'Finished' : model.result.termination;
        clearInterval(modelTick); modelTick = null;
      }
      render();
    }, 180);
  } catch (error) { $('verdict').textContent = `Could not start: ${error.message}`; }
}
function beginDriving() {
  if (session && !result && !driveTick) {
    $('human-status').textContent = 'Driving';
    $('verdict').textContent = 'Keep the vehicle upright over rocks and jumps.';
    driveTick = setInterval(step, 60);
  }
}
async function step() {
  if (!session || result || busy) return;
  busy = true;
  try {
    const action = (keys.gas ? 1 : 0) + (keys.brake ? 2 : 0);
    const data = await api('/api/step', { session_id: session, action });
    human = data.human; result = data.result; render();
    if (result) {
      clearInterval(driveTick); driveTick = null;
      $('human-status').textContent = result.success ? 'Finished' : result.termination;
      const win = result.score > model.result.score;
      $('verdict').className = `verdict ${win ? 'win' : 'loss'}`;
      $('verdict').textContent = win
        ? `You beat the model by ${(result.score - model.result.score).toFixed(0)} points. Try another course or restart.`
        : `The model scored ${(model.result.score - result.score).toFixed(0)} points more. Restart for another attempt.`;
    }
  } catch (error) {
    clearInterval(driveTick); driveTick = null;
    $('verdict').textContent = `Run paused: ${error.message}`;
  } finally { busy = false; }
}
function bindPedal(id, key) {
  const button = $(id);
  button.addEventListener('pointerdown', event => { event.preventDefault(); button.setPointerCapture(event.pointerId); keys[key] = true; button.classList.add('pressed'); beginDriving(); });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture'])
    button.addEventListener(name, () => { keys[key] = false; button.classList.remove('pressed'); });
}
const keyMap = { ArrowRight: 'gas', d: 'gas', D: 'gas', ArrowLeft: 'brake', a: 'brake', A: 'brake' };
window.addEventListener('keydown', event => { if (keyMap[event.key]) { event.preventDefault(); keys[keyMap[event.key]] = true; beginDriving(); } });
window.addEventListener('keyup', event => { if (keyMap[event.key]) { event.preventDefault(); keys[keyMap[event.key]] = false; } });
window.addEventListener('blur', () => { keys.gas = keys.brake = false; });
bindPedal('gas', 'gas'); bindPedal('brake', 'brake');
$('restart').addEventListener('click', () => selected && start(selected));
api('/api/challenges').then(data => {
  courses = data.courses;
  $('courses').innerHTML = Object.entries(courses).map(([id, c], index) =>
    `<button class="course" data-id="${id}"><span class="num">COURSE 0${index + 1} · ${c.difficulty.toUpperCase()}</span><strong>${c.name}</strong><span class="details">300 m · Fixed seed ${c.seed} →</span></button>`
  ).join('');
  document.querySelectorAll('.course').forEach(button => button.addEventListener('click', () => start(button.dataset.id)));
}).catch(error => { $('verdict').textContent = `Unable to load courses: ${error.message}`; });
render();

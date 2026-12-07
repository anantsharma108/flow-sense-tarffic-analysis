const form = document.querySelector('#analyse-form');
const file = document.querySelector('#video');
const message = document.querySelector('#message');
file.addEventListener('change', () => document.querySelector('#file-name').textContent = file.files[0]?.name || 'MP4, AVI, MOV, MKV or WEBM · max 500 MB');
form.addEventListener('submit', async event => {
  event.preventDefault(); const button = form.querySelector('button');
  button.disabled = true; button.innerHTML = 'Analysing video…'; message.textContent = 'Tracking vehicles and applying all three safety rules. This can take a few minutes.';
  try {
    const response = await fetch('/analyse', {method:'POST', body:new FormData(form)}); const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Analysis failed.');
    const metrics = [['Vehicles', data.unique_vehicles], ['Wrong way', data.wrong_way_events], ['Illegal parking', data.illegal_parking_events], ['Emergency', data.emergency_detected ? 'YES' : '—'], ['Duration', `${data.duration_seconds}s`]];
    document.querySelector('#metrics').innerHTML = metrics.map(([label,value]) => `<article><span>${label}</span><strong>${value}</strong></article>`).join('');
    const incidentList = data.incidents?.length ? data.incidents.map(item => `<article class="incident"><img src="${item.image_url}" alt="${item.type} evidence"><div><b>${item.type}</b><span>Vehicle #${item.vehicle_id} · ${item.timestamp_seconds}s</span></div></article>`).join('') : '<p class="empty">No incidents met the selected rules in this video.</p>';
    document.querySelector('#incidents').innerHTML = `<h3>Incident evidence</h3><div class="incident-grid">${incidentList}</div>`;
    const video = document.querySelector('#processed-video'); video.src = data.video_url; video.load(); document.querySelector('#result').hidden = false; document.querySelector('#result').scrollIntoView({behavior:'smooth'}); message.textContent = 'Finished.';
  } catch (error) { message.textContent = error.message; } finally { button.disabled = false; button.innerHTML = 'Run integrated analysis <span>→</span>'; }
});

let from = null;
let timer;

function canvasFromData(data)
{
    const canvas = document.createElement('canvas');
    const size = 4;
    canvas.width = data[0].length * size;
    canvas.height = data.length * size;
    const ctx = canvas.getContext('2d');

    data.forEach((row, y) => row.forEach((color, x) => {
        ctx.fillStyle = color;
        ctx.fillRect(x * size, y * size, size, size);
    }));
    return canvas;
}

function drawElement(
    name,
    {render: data, dims, col_labels, row_labels, legend, values}
)
{
    const el = document.createElement('div');
    el.className = 'unit';
    el.append(name, canvasFromData(data));
    return el;
}

function renderTrace(trace) {
    const panel = document.getElementById('animation_container');
    panel.replaceChildren();
    if (!trace) return;
    for (const [stage_name, stage_data] of Object.entries(trace)) {
        if (!stage_data.render.length) continue;
        panel.append(drawElement(stage_name, stage_data));
    }
}

function setTimer(elapsed, gameOver) {
    clearInterval(timer);
    const clock = document.getElementById('timer');
    const start = performance.now();
    function tick() {
        const seconds = Math.floor((elapsed ?? 0) + (performance.now() - start) / 1000);
        clock.textContent = [Math.floor(seconds / 60), seconds % 60]
            .map(n => String(n).padStart(2, '0')).join(':');
    }
    tick();
    if (elapsed !== null && !gameOver) timer = setInterval(tick, 1000);
}

document.addEventListener('DOMContentLoaded', () => {
    const {elapsed, gameOver, trace} = JSON.parse(document.getElementById('game-state').textContent);
    setTimer(elapsed, gameOver);
    if (trace || gameOver) renderTrace(trace);
});

document.addEventListener('click', event => {
    const square = event.target.closest('.square');
    if (!square) return;

    const pos = [...square.classList].at(-1);

    if (from === null) {
        from = pos;
        square.style.fill = 'yellow';
    } else {
        console.log(from + pos);
        sendMove(from + pos);
        from = null;
    }
});

async function sendMove(move) {
    const board = document.getElementById('board');
    board.inert = true;
    const response = await fetch('/move', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ move })
    });
    if (response.status === 409) {
        const dialog = document.getElementById('promotion');

        dialog.returnValue = '';
        dialog.onclose = () => {
            if (dialog.returnValue)
                sendMove(move + dialog.returnValue);
            else
                location.reload();
        };

        dialog.showModal();
        return;
    }

    if (!response.ok) {
        console.log('Illegal move');
        location.reload();
        return;
    }

    const state = await response.json();
    board.innerHTML = state.board;
    board.inert = state.game_over;
    setTimer(state.elapsed, state.game_over);
    document.getElementById('status').textContent = state.status;
    document.getElementById('balance').textContent = state.material;

    renderTrace(state.trace);
}

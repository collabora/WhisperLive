const listeners = new Set();
const button = () => document.querySelector('#transcription button');

function send(type, data = {}) {
    const respond = jest.fn();
    for (const listener of listeners) listener({ type, data }, {}, respond);
    return respond;
}

function transcript(text, captionLines = 3) {
    send('transcript', { data: JSON.stringify({ segments: [{ text }] }), captionLines });
}

function makeWindow() {
    const popup = new EventTarget();
    popup.document = document.implementation.createHTMLDocument();
    popup.closed = false;
    popup.close = jest.fn(() => {
        popup.closed = true;
        popup.dispatchEvent(new Event('pagehide'));
    });
    return popup;
}

beforeEach(() => {
    window.chrome = { runtime: { onMessage: {
        addListener: fn => listeners.add(fn),
        removeListener: fn => listeners.delete(fn),
    } } };
    window.documentPictureInPicture = { requestWindow: jest.fn() };
    jest.resetModules();
    require('../content.js');
});

afterEach(() => {
    document.body.replaceChildren();
    listeners.clear();
    delete window.documentPictureInPicture;
    delete window.chrome;
});

test('mirrors live captions as text on demand and closes on stop', async () => {
    const popup = makeWindow();
    const request = window.documentPictureInPicture.requestWindow.mockResolvedValue(popup);
    transcript('first line', 1);
    expect(request).not.toHaveBeenCalled();
    button().click();
    button().click();
    await Promise.resolve();
    expect(request).toHaveBeenCalledTimes(1);
    expect(popup.document.body.textContent.trim()).toBe('first line');
    transcript('<b>你好</b>', 1);
    expect(popup.document.body.textContent.trim()).toBe('<b>你好</b>');
    expect(popup.document.querySelector('b')).toBeNull();
    expect(document.getElementById('t0').textContent.trim()).toBe('<b>你好</b>');
    expect(send('STOP')).toHaveBeenCalledWith({ data: 'STOPPED' });
    expect(popup.close).toHaveBeenCalledTimes(1);
    expect(document.getElementById('transcription')).toBeNull();
});

test('continues inline after denial, manual close and reopening', async () => {
    const first = makeWindow();
    const second = makeWindow();
    window.documentPictureInPicture.requestWindow
        .mockRejectedValueOnce(new DOMException('Blocked', 'NotAllowedError'))
        .mockResolvedValueOnce(first)
        .mockResolvedValueOnce(second);
    transcript('one');
    button().click();
    await Promise.resolve();
    expect(button().disabled).toBe(false);
    expect(document.getElementById('t0').textContent.trim()).toBe('one');
    button().click();
    await Promise.resolve();
    first.close();
    transcript('two');
    expect(first.document.body.textContent.trim()).toBe('one');
    button().click();
    await Promise.resolve();
    expect(second.document.body.textContent.trim()).toBe('two');
    button().click();
    expect(second.close).toHaveBeenCalledTimes(1);
});

test('stop while opening prevents an old window receiving a later session', async () => {
    let open;
    window.documentPictureInPicture.requestWindow.mockReturnValue(new Promise(resolve => { open = resolve; }));
    transcript('old');
    button().click();
    send('STOP');
    transcript('new');
    const stale = makeWindow();
    open(stale);
    await Promise.resolve();
    expect(stale.close).toHaveBeenCalledTimes(1);
    expect(stale.document.body.textContent).toBe('');
    expect(document.getElementById('t0').textContent.trim()).toBe('new');
});

test('injecting content.js again releases the previous capture', async () => {
    const popup = makeWindow();
    window.documentPictureInPicture.requestWindow.mockResolvedValue(popup);
    transcript('old');
    button().click();
    await Promise.resolve();
    jest.resetModules();
    require('../content.js');
    expect(listeners.size).toBe(1);
    expect(popup.close).toHaveBeenCalledTimes(1);
    transcript('new');
    expect(document.querySelectorAll('#transcription button')).toHaveLength(1);
});

test('unsupported browsers keep inline captions and stop also works before any transcript', () => {
    delete window.documentPictureInPicture;
    expect(send('showWaitPopup', 2)).toHaveBeenCalledWith({ data: 'popup' });
    expect(send('STOP')).toHaveBeenCalledWith({ data: 'STOPPED' });
    transcript('inline');
    expect(button()).toBeNull();
    expect(document.getElementById('t0').textContent.trim()).toBe('inline');
});

test('uses only the configured visible lines, never the measurement span', async () => {
    const popup = makeWindow();
    window.documentPictureInPicture.requestWindow.mockResolvedValue(popup);
    transcript('ready', 2);
    const measure = document.getElementById('t2');
    measure.style.lineHeight = '30px';
    Object.defineProperty(measure, 'offsetHeight', {
        get: () => 30 * measure.textContent.trim().split(/\s+/).length,
    });
    transcript('one two three', 2);
    button().click();
    await Promise.resolve();
    expect(popup.document.body.textContent.trim()).toBe('two three');
    expect(measure.textContent).toBe('');
});

test('stopping with a floating window still exports the last incomplete segment once', async () => {
    const popup = makeWindow();
    window.documentPictureInPicture.requestWindow.mockResolvedValue(popup);
    window.URL.createObjectURL = jest.fn(() => 'blob:captions');
    window.URL.revokeObjectURL = jest.fn();
    const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    try {
        const data = JSON.stringify({ segments: [{ start: 0, end: 1, text: 'last', completed: false }] });
        send('transcript', { data, saveCaptions: true });
        button().click();
        await Promise.resolve();
        send('STOP', { saveCaptions: true });
        expect(click).toHaveBeenCalledTimes(1);
        const reader = new FileReader();
        const result = new Promise(resolve => { reader.onload = () => resolve(reader.result); });
        reader.readAsText(window.URL.createObjectURL.mock.calls[0][0]);
        expect(await result).toBe('1\n00:00:00,000 --> 00:00:01,000\nlast');
        expect(popup.close).toHaveBeenCalledTimes(1);
    } finally {
        click.mockRestore();
        delete window.URL.createObjectURL;
        delete window.URL.revokeObjectURL;
    }
});

test('the height probe does not count caption padding as a second line', async () => {
    const popup = makeWindow();
    window.documentPictureInPicture.requestWindow.mockResolvedValue(popup);
    transcript('ready');
    const measure = document.getElementById('t3');
    measure.style.lineHeight = '30px';
    Object.defineProperty(measure, 'offsetHeight', {
        get() {
            const style = getComputedStyle(this);
            return 30 + parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
        },
    });
    transcript('test 1');
    button().click();
    await Promise.resolve();
    expect(popup.document.body.textContent).toBe('test 1');
    expect(document.getElementById('t0').textContent.trim()).toBe('test 1');
});

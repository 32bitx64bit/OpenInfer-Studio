import QtQuick
import QtTest
import "../../apps/desktop/qml/workspaces"

TestCase {
    id: testCase
    name: "ChatWorkspaceToolWarnings"
    width: 1200
    height: 760
    visible: true
    when: windowShown

    property var ws

    QtObject {
        id: fakeStore
        property var instances: []
        property var instancesByModel: ({})
        property bool experimentalAudio: false
        property bool toolsEnabled: true
        property var activeTools: []
        property int activeToolCount: 0
        property int connectedMcpCount: 0
        property var toolsCatalog: ({ "pending_approvals": [] })
        property string lastCopied: ""
        property var toasts: []
        function chatModels() { return [] }
        function modelById(id) { return null }
        function loopInfo(m) { return null }
        function instanceState(id) { return "" }
        function copyText(txt, label) { lastCopied = String(txt || "") }
        function toast(txt, kind) { toasts = toasts.concat([{ text: txt, kind: kind }]) }
        function refreshInstances() {}
    }

    QtObject {
        id: fakeApi
        property var conversations: [{ "id": "conv-1", "title": "Tools chat", "model_id": "", "archived": false, "params": {}, "system": "" }]
        property var messages: [
            { "id": "m1", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Run a tool" }
        ]
        property var posts: []
        function get(path, cb) {
            if (path === "/api/v1/chat") cb(200, { "conversations": conversations })
            else if (path.indexOf("/messages") > 0) cb(200, { "messages": messages })
            else cb(200, {})
        }
        function post(path, body, cb) {
            posts = posts.concat([{ path: path, body: body }])
            cb(200, { "ok": true })
        }
        function patch(path, body, cb) { cb(200, {}) }
        function del(path, cb) { cb(200, {}) }
    }

    QtObject {
        id: fakeEvents
        signal eventReceived(string name, var payload)
        signal reconnected()
    }

    Component {
        id: wsComponent
        ChatWorkspace {
            width: testCase.width
            height: testCase.height
            store: fakeStore
            api: fakeApi
            events: fakeEvents
        }
    }

    function init() {
        fakeStore.lastCopied = ""
        fakeStore.toasts = []
        fakeApi.posts = []
        fakeApi.messages = [
            { "id": "m1", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Run a tool" }
        ]
        ws = createTemporaryObject(wsComponent, testCase)
        verify(ws !== null)
        wait(40)
    }

    function cleanup() {
        ws = null
    }

    function repeatLine(prefix, count) {
        var arr = []
        for (var i = 0; i < count; i++) arr.push(prefix + " line " + i + ": tool calling schema / jinja error detail")
        return arr.join("\n")
    }

    function test_hugeErrorBanner_isCappedAndScrollable() {
        ws.errorText = "tool calling requires --jinja on llama-server:\n" + repeatLine("ERR", 160)
        wait(60)

        var banner = findChild(ws, "chatErrorBanner")
        var flick = findChild(ws, "chatErrorFlick")
        var list = findChild(ws, "chatMessageList")
        var composer = findChild(ws, "chatComposerBar")
        var dismissBtn = findChild(ws, "chatErrorDismiss")

        verify(banner !== null)
        verify(flick !== null)
        verify(list !== null)
        verify(composer !== null)
        verify(dismissBtn !== null)

        verify(banner.height <= 190, "Error banner expanded too tall: " + banner.height)
        verify(list.height >= 240, "Chat list crushed by error banner: " + list.height)
        verify(composer.y + composer.height <= ws.height + 1, "Composer pushed off-screen: " + (composer.y + composer.height) + " > " + ws.height)
        verify(flick.contentHeight > flick.height, "Error text should overflow inside scrollable flickable")
        verify(flick.interactive, "Error flickable should be interactive when overflowing")

        mouseWheel(flick, flick.width / 2, flick.height / 2, 0, -240)
        tryVerify(function() { return flick.contentY > 0 }, 500, "Error flickable should scroll with mouse wheel")

        // Copy button copies full error text.
        var copyBtn = findChild(ws, "chatErrorCopy")
        verify(copyBtn !== null)
        copyBtn.clicked()
        verify(fakeStore.lastCopied.indexOf("tool calling requires --jinja") === 0)

        // Dismiss button stays visible inside the banner and clears errorText.
        var dismissPos = dismissBtn.mapToItem(ws, 0, 0)
        verify(dismissPos.y >= 0 && dismissPos.y + dismissBtn.height <= ws.height, "Dismiss button off-screen")
        dismissBtn.clicked()
        wait(20)
        compare(ws.errorText, "")
        verify(!banner.visible)
    }

    function test_shortErrorAndMinimumHeight_stayCompactAndProportional() {
        ws.errorText = "Select a model before generating."
        wait(40)
        var banner = findChild(ws, "chatErrorBanner")
        var flick = findChild(ws, "chatErrorFlick")
        verify(banner !== null && flick !== null)
        compare(banner.height, 46)
        verify(!flick.interactive, "Short 1-line error should not need scrolling")

        ws.height = 480
        ws.errorText = repeatLine("SHORT_WIN_ERR", 120)
        wait(60)
        var list = findChild(ws, "chatMessageList")
        var composer = findChild(ws, "chatComposerBar")
        verify(banner.height <= Math.floor(480 * 0.32) + 1, "Banner should scale down on minimum-height window: " + banner.height)
        verify(list.height >= 120, "Chat list should remain visible on minimum-height window: " + list.height)
        verify(composer.y + composer.height <= ws.height + 1, "Composer should stay on-screen on minimum-height window")
    }

    function test_hugeSingleLineErrorBanner_wrapsWithoutOverflow() {
        var chunk = ""
        for (var i = 0; i < 400; i++) chunk += "tool_schema_token_" + i + "_"
        ws.errorText = chunk
        wait(60)

        var banner = findChild(ws, "chatErrorBanner")
        var flick = findChild(ws, "chatErrorFlick")
        var list = findChild(ws, "chatMessageList")
        verify(banner !== null && flick !== null && list !== null)

        verify(banner.height <= 190, "Single-line error banner expanded too tall: " + banner.height)
        verify(list.height >= 240, "Chat list crushed by single-line error: " + list.height)
        verify(flick.contentWidth <= flick.width + 1, "Error text overflowed horizontally")
        verify(flick.contentHeight > flick.height, "Wrapped single-line error should scroll vertically")
    }

    function test_hugeStickyApprovalBar_isCappedAndScrollable() {
        var bigLines = []
        for (var i = 0; i < 160; i++) bigLines.push('  "line_' + i + '": "some very long argument payload content for write_file"')
        var bigArgs = "{\n" + bigLines.join(",\n") + "\n}"

        fakeEvents.eventReceived("chat.tool_call", {
            "conv_id": "conv-1",
            "message_id": "m2",
            "call_id": "call-big-1",
            "name": "write_file",
            "source": "builtin",
            "server_name": "",
            "arguments": bigArgs,
            "dangerous": true,
            "requires_approval": true,
            "status": "pending_approval"
        })
        wait(60)

        var bar = findChild(ws, "stickyApprovalBar")
        var argsFlick = findChild(ws, "stickyApprovalArgsFlick")
        var list = findChild(ws, "chatMessageList")
        var composer = findChild(ws, "chatComposerBar")
        var denyBtn = findChild(ws, "stickyApprovalDeny")

        verify(bar !== null)
        verify(argsFlick !== null)
        verify(list !== null)
        verify(composer !== null)
        verify(denyBtn !== null)

        verify(bar.visible)
        verify(bar.height <= 210, "Sticky approval bar expanded too tall: " + bar.height)
        verify(list.height >= 200, "Chat list crushed by sticky approval bar: " + list.height)
        verify(composer.y + composer.height <= ws.height + 1, "Composer pushed off-screen by sticky approval bar")
        verify(argsFlick.contentHeight > argsFlick.height, "Approval arguments should overflow inside scrollable area")
        verify(argsFlick.interactive, "Approval arguments flickable should be interactive")

        mouseWheel(argsFlick, argsFlick.width / 2, argsFlick.height / 2, 0, -240)
        tryVerify(function() { return argsFlick.contentY > 0 }, 500, "Approval arguments flickable should scroll with mouse wheel")

        var denyPos = denyBtn.mapToItem(ws, 0, 0)
        verify(denyPos.y >= 0 && denyPos.y + denyBtn.height <= ws.height, "Deny button off-screen")
        denyBtn.clicked()
        wait(20)
        compare(ws.pendingApprovalList.length, 0)
        verify(!bar.visible)
    }

    function test_inlineToolCallCard_wrapsAndCapsHugeArgsAndOutput() {
        var bigSingleLine = '{"path":"/tmp/test.txt","content":"' + new Array(400).join("abcdefghij") + '"}'
        var bigOutput = repeatLine("OUT", 150)

        fakeApi.messages = [
            { "id": "m1", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Write big file" },
            {
                "id": "m2", "conv_id": "conv-1", "parent_id": "m1", "role": "assistant", "content": "",
                "tool_calls": [
                    { "id": "call-inline-1", "type": "function", "function": { "name": "write_file", "arguments": bigSingleLine } }
                ]
            },
            {
                "id": "m3", "conv_id": "conv-1", "parent_id": "m2", "role": "tool",
                "tool_call_id": "call-inline-1", "tool_name": "write_file", "content": bigOutput,
                "stats": { "status": "error", "is_error": true, "source": "builtin", "duration_ms": 12 }
            }
        ]
        ws.selectConversation(fakeApi.conversations[0])
        ws.setToolExpanded("call-inline-1", true)
        wait(80)

        var argsBox = findChild(ws, "toolArgsBox")
        var argsFlick = findChild(ws, "toolArgsFlick")
        var outBox = findChild(ws, "toolOutputBox")
        var outFlick = findChild(ws, "toolOutputFlick")

        verify(argsBox !== null && argsFlick !== null)
        verify(outBox !== null && outFlick !== null)

        verify(argsBox.height <= 145, "Inline tool args box too tall: " + argsBox.height)
        verify(argsFlick.contentWidth <= argsFlick.width + 1, "Inline tool args overflowed horizontally")
        verify(argsFlick.contentHeight > argsFlick.height, "Wrapped inline tool args should scroll vertically")

        verify(outBox.height <= 225, "Inline tool output box too tall: " + outBox.height)
        verify(outFlick.contentWidth <= outFlick.width + 1, "Inline tool output overflowed horizontally")
        verify(outFlick.contentHeight > outFlick.height, "Inline tool output should scroll vertically")
    }
}

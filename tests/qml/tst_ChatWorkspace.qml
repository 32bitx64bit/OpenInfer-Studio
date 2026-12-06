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
        function chatModels() { return [{ "id": "mdl-1", "alias": "Test Model", "quantization": "Q4_K_M" }] }
        function modelById(id) { return id === "mdl-1" ? { "id": "mdl-1", "alias": "Test Model", "quantization": "Q4_K_M" } : null }
        function loopInfo(m) { return null }
        function instanceState(id) { return id === "mdl-1" ? "ready" : "" }
        function copyText(txt, label) { lastCopied = String(txt || "") }
        function toast(txt, kind) { toasts = toasts.concat([{ text: txt, kind: kind }]) }
        function refreshInstances() {}
    }

    QtObject {
        id: fakeApi
        property var conversations: [{ "id": "conv-1", "title": "Tools chat", "model_id": "mdl-1", "archived": false, "params": {}, "system": "" }]
        property var messages: [
            { "id": "m1", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Run a tool" }
        ]
        property var posts: []
        property string nextGenerateMsgId: ""
        function get(path, cb) {
            if (path === "/api/v1/chat") cb(200, { "conversations": conversations })
            else if (path.indexOf("/messages") > 0) cb(200, { "messages": messages })
            else cb(200, {})
        }
        function post(path, body, cb) {
            posts = posts.concat([{ path: path, body: body }])
            if (path.indexOf("/generate") > 0 && nextGenerateMsgId !== "") {
                cb(202, { "message_id": nextGenerateMsgId })
                return
            }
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
        fakeApi.nextGenerateMsgId = ""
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

    function buildLongHistory(turns) {
        var msgs = []
        var prev = ""
        for (var i = 0; i < turns; i++) {
            var uid = "u-" + i
            var aid = "a-" + i
            msgs.push({
                "id": uid, "conv_id": "conv-1", "parent_id": prev, "role": "user",
                "content": "Question turn " + i + ": explain detail " + i
            })
            msgs.push({
                "id": aid, "conv_id": "conv-1", "parent_id": uid, "role": "assistant",
                "content": "Answer turn " + i + ":\n\n" + repeatLine("Paragraph " + i, 8)
                    + "\n\n```python\ndef turn_" + i + "(x):\n    return x * " + (i + 1) + "\n```\n\nEnd of turn " + i + "."
            })
            prev = aid
        }
        return msgs
    }

    function test_selectLongConversation_opensAtBottom() {
        fakeApi.messages = buildLongHistory(8)
        ws.selectConversation(fakeApi.conversations[0])
        wait(120)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)
        verify(list.contentHeight > list.height + 300, "Expected long scrollable chat, got contentHeight=" + list.contentHeight)
        var maxY = Math.max(0, list.contentHeight - list.height)
        tryVerify(function() {
            var m = Math.max(0, list.contentHeight - list.height)
            return list.contentY >= m - 4 && list.contentY <= m + 2
        }, 600, "Long conversation should open at bottom; contentY=" + list.contentY + " maxY=" + maxY)
    }

    function test_scrollStaysAtBottom_afterStreamFinishesAndMessagesReload() {
        var hist = buildLongHistory(7)
        var lastHistId = hist[hist.length - 1].id
        fakeApi.messages = hist
        ws.selectConversation(fakeApi.conversations[0])
        wait(120)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)
        verify(list.contentHeight > list.height + 300)

        // Start a new turn and stream a long reasoning + markdown + code response.
        var newUser = { "id": "u-live", "conv_id": "conv-1", "parent_id": lastHistId, "role": "user", "content": "Write a detailed guide" }
        var newAsstPlaceholder = { "id": "a-live", "conv_id": "conv-1", "parent_id": "u-live", "role": "assistant", "content": "", "reasoning": "" }
        fakeApi.messages = hist.concat([newUser, newAsstPlaceholder])

        ws.generating = true
        ws.beginStreamingMessage("a-live")
        fakeEvents.eventReceived("chat.message", { "conv_id": "conv-1", "message": newUser })
        wait(180)

        var fullReasoning = repeatLine("THINKING", 25)
        var fullAnswer = "## Detailed Solution\n\n" + repeatLine("ANSWER_BODY", 25)
            + "\n\n```go\npackage main\n\nfunc main() {\n\tprintln(\"hello\")\n}\n```\n\nFinal conclusion line."

        // Stream chunks
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-live", "reasoning_delta": fullReasoning })
        wait(60)
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-live", "delta": fullAnswer })
        wait(80)

        // Track minimum contentY observed once the response finishes so we catch any jump to top.
        var minYAfterDone = list.contentY
        var spy = Qt.createQmlObject(
            'import QtQuick; Connections { ignoreUnknownSignals: true; property var onY; function onContentYChanged() { if (onY) onY() } }',
            testCase
        )
        spy.target = list
        spy.onY = function() {
            if (list.contentY < minYAfterDone) minYAfterDone = list.contentY
        }

        // Persist final message on backend, then emit done.
        var finalAsst = {
            "id": "a-live", "conv_id": "conv-1", "parent_id": "u-live", "role": "assistant",
            "content": fullAnswer, "reasoning": fullReasoning,
            "stats": { "tokens_per_second": 42.5 }
        }
        fakeApi.messages = hist.concat([newUser, finalAsst])
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-live", "done": true, "stats": { "tokens_per_second": 42.5 } })

        // Wait past reloadMessagesTimer (140ms) + scrollEndTimer (40ms) + markdown/code layout settle.
        wait(360)
        spy.destroy()

        var maxY = Math.max(0, list.contentHeight - list.height)
        verify(maxY > 500, "Expected tall chat after response, maxY=" + maxY)
        verify(minYAfterDone > 200, "Chat jumped back toward top after stream finished! minYAfterDone=" + minYAfterDone + " maxY=" + maxY)
        verify(list.contentY >= maxY - 4 && list.contentY <= maxY + 2,
            "Chat did not stay at bottom after stream finished: contentY=" + list.contentY + " maxY=" + maxY)
    }

    function test_scrollStaysAtBottom_afterPreviousScrollUpAndNewSend() {
        var hist = buildLongHistory(7)
        var lastHistId = hist[hist.length - 1].id
        fakeApi.messages = hist
        ws.selectConversation(fakeApi.conversations[0])
        wait(120)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)

        // User scrolls up earlier in the conversation, disabling stickToEnd.
        mouseWheel(list, list.width / 2, list.height / 2, 0, 360)
        wait(200)
        verify(list.contentY < Math.max(0, list.contentHeight - list.height) - 20,
            "Expected wheel up to move off bottom, contentY=" + list.contentY)

        // Now user sends a brand new message via the real send() path.
        var newUser = { "id": "u-send", "conv_id": "conv-1", "parent_id": lastHistId, "role": "user", "content": "New prompt" }
        var finalAsst = {
            "id": "a-send", "conv_id": "conv-1", "parent_id": "u-send", "role": "assistant",
            "content": "Fresh answer:\n\n" + repeatLine("FRESH", 18)
        }
        fakeApi.nextGenerateMsgId = "a-send"
        fakeApi.messages = hist.concat([newUser, { "id": "a-send", "conv_id": "conv-1", "parent_id": "u-send", "role": "assistant", "content": "" }])

        var composer = findChild(ws, "chatComposerBar")
        verify(composer !== null)
        ws.pendingAudioPath = "/tmp/fake.wav"
        ws.pendingAudioName = "fake.wav"
        ws.send()
        wait(60)

        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-send", "delta": finalAsst.content })
        wait(80)

        fakeApi.messages = hist.concat([newUser, finalAsst])
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-send", "done": true, "stats": { "tokens_per_second": 30 } })
        wait(320)

        var maxY = Math.max(0, list.contentHeight - list.height)
        verify(list.contentY >= maxY - 4 && list.contentY <= maxY + 2,
            "Sending a new message after scrolling up should pin to bottom and stay there after done: contentY=" + list.contentY + " maxY=" + maxY)
    }

    function test_userScrolledUpDuringStream_doesNotJumpToTopOnDone() {
        var hist = buildLongHistory(7)
        var lastHistId = hist[hist.length - 1].id
        fakeApi.messages = hist
        ws.selectConversation(fakeApi.conversations[0])
        wait(120)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)

        var newUser = { "id": "u-mid", "conv_id": "conv-1", "parent_id": lastHistId, "role": "user", "content": "Keep writing" }
        var placeholder = { "id": "a-mid", "conv_id": "conv-1", "parent_id": "u-mid", "role": "assistant", "content": "" }
        fakeApi.messages = hist.concat([newUser, placeholder])

        ws.generating = true
        ws.beginStreamingMessage("a-mid")
        fakeEvents.eventReceived("chat.message", { "conv_id": "conv-1", "message": newUser })
        wait(180)
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-mid", "delta": repeatLine("STREAM_A", 12) })
        wait(80)

        // User scrolls up to read earlier messages mid-stream (middle of history, well above 0 and well below maxY).
        var targetMidY = Math.round(Math.max(0, list.contentHeight - list.height) * 0.45)
        verify(targetMidY > 250)
        for (var w = 0; w < 6 && list.contentY > targetMidY; w++) {
            mouseWheel(list, list.width / 2, list.height / 2, 0, 360)
            wait(40)
        }
        wait(200)
        var readingY = list.contentY
        var maxBefore = Math.max(0, list.contentHeight - list.height)
        verify(readingY > 150 && readingY < maxBefore - 100,
            "Setup expected readingY in middle of chat; readingY=" + readingY + " maxBefore=" + maxBefore)

        // More tokens arrive, then stream completes and /messages reloads.
        var fullText = repeatLine("STREAM_A", 12) + "\n" + repeatLine("STREAM_B", 20)
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-mid", "delta": "\n" + repeatLine("STREAM_B", 20) })
        wait(80)
        fakeApi.messages = hist.concat([newUser, { "id": "a-mid", "conv_id": "conv-1", "parent_id": "u-mid", "role": "assistant", "content": fullText }])
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-mid", "done": true, "stats": { "tokens_per_second": 35 } })
        wait(340)

        // User should remain near readingY — neither yanked to bottom nor jumped to top (0)!
        verify(Math.abs(list.contentY - readingY) < 40,
            "Scrolled-up user position should be preserved across stream end & reload; readingY=" + readingY + " now=" + list.contentY)
    }

    function test_collapseReasoning_clampsWithoutJumpingToTop() {
        var hist = buildLongHistory(6)
        var lastHistId = hist[hist.length - 1].id
        var withReason = {
            "id": "a-reason", "conv_id": "conv-1", "parent_id": lastHistId, "role": "assistant",
            "reasoning": repeatLine("LONG_THOUGHT", 40),
            "content": "Concise final answer.\n\n" + repeatLine("FINAL", 6)
        }
        fakeApi.messages = hist.concat([withReason])
        ws.setReasoningExpanded("a-reason", true)
        ws.selectConversation(fakeApi.conversations[0])
        wait(140)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)
        var maxBefore = Math.max(0, list.contentHeight - list.height)
        verify(list.contentY >= maxBefore - 4)

        // Collapse reasoning and wait for opacity/height animation to complete.
        ws.toggleReasoning("a-reason")
        wait(350)

        var maxAfter = Math.max(0, list.contentHeight - list.height)
        verify(maxAfter < maxBefore - 100, "Collapsing reasoning should shrink contentHeight")
        verify(list.contentY > 100, "Collapsing reasoning should not jump to top: contentY=" + list.contentY)
        verify(list.contentY >= maxAfter - 4 && list.contentY <= maxAfter + 2,
            "Collapsing reasoning should clamp cleanly to new bottom: contentY=" + list.contentY + " maxAfter=" + maxAfter)
    }

    function test_singleLongTurnInNewChat_staysAtBottomOnDone() {
        fakeApi.messages = []
        ws.selectConversation(fakeApi.conversations[0])
        wait(60)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)

        var u1 = { "id": "u-first", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Write a long tutorial" }
        var a1Empty = { "id": "a-first", "conv_id": "conv-1", "parent_id": "u-first", "role": "assistant", "content": "" }
        fakeApi.nextGenerateMsgId = "a-first"
        fakeApi.messages = [u1, a1Empty]

        ws.pendingAudioPath = "/tmp/fake.wav"
        ws.pendingAudioName = "fake.wav"
        ws.send()
        fakeEvents.eventReceived("chat.message", { "conv_id": "conv-1", "message": u1 })
        wait(180)

        var paras = []
        for (var p = 0; p < 45; p++) paras.push("Paragraph " + p + ": detailed explanation text about local inference.")
        var longReply = "# Complete Guide\n\n" + paras.join("\n\n")
            + "\n\n```javascript\nfunction demo(n) {\n  return n * 2;\n}\n```\n\n"
            + "Final summary paragraph."
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-first", "delta": longReply })
        wait(80)

        var minYAfterDone = list.contentY
        verify(minYAfterDone > 300, "Expected long first turn to scroll past top while streaming, got " + minYAfterDone)
        var spy = Qt.createQmlObject(
            'import QtQuick; Connections { ignoreUnknownSignals: true; property var onY; function onContentYChanged() { if (onY) onY() } }',
            testCase
        )
        spy.target = list
        spy.onY = function() {
            if (list.contentY < minYAfterDone) minYAfterDone = list.contentY
        }

        fakeApi.messages = [u1, { "id": "a-first", "conv_id": "conv-1", "parent_id": "u-first", "role": "assistant", "content": longReply }]
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-first", "done": true, "stats": { "tokens_per_second": 50 } })
        wait(320)
        spy.destroy()

        var maxY = Math.max(0, list.contentHeight - list.height)
        verify(maxY > 400, "Expected tall markdown reply, maxY=" + maxY)
        verify(minYAfterDone > 300, "Single-turn long reply jumped toward top on done! minYAfterDone=" + minYAfterDone + " maxY=" + maxY)
        verify(list.contentY >= maxY - 4 && list.contentY <= maxY + 2,
            "Single-turn long reply should stay at bottom on done: contentY=" + list.contentY + " maxY=" + maxY)
    }

    function test_singleLongTurn_scrolledUpUser_notClampedToZeroOnCodeSplit() {
        fakeApi.messages = []
        ws.selectConversation(fakeApi.conversations[0])
        wait(60)

        var list = findChild(ws, "chatMessageList")
        verify(list !== null)

        var u1 = { "id": "u-s1", "conv_id": "conv-1", "parent_id": "", "role": "user", "content": "Show code" }
        var a1Empty = { "id": "a-s1", "conv_id": "conv-1", "parent_id": "u-s1", "role": "assistant", "content": "" }
        fakeApi.nextGenerateMsgId = "a-s1"
        fakeApi.messages = [u1, a1Empty]

        ws.pendingAudioPath = "/tmp/fake.wav"
        ws.pendingAudioName = "fake.wav"
        ws.send()
        fakeEvents.eventReceived("chat.message", { "conv_id": "conv-1", "message": u1 })
        wait(180)

        var paras = []
        for (var p = 0; p < 30; p++) paras.push("Paragraph " + p + ": long streaming body content.")
        var longReply = paras.join("\n\n") + "\n\n```python\nprint('hello')\n```\n\nDone."
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-s1", "delta": longReply })
        wait(80)

        // User scrolls up to middle of the single long streaming reply.
        var maxBefore = Math.max(0, list.contentHeight - list.height)
        verify(maxBefore > 400)
        for (var w = 0; w < 5 && list.contentY > maxBefore * 0.5; w++) {
            mouseWheel(list, list.width / 2, list.height / 2, 0, 360)
            wait(40)
        }
        wait(180)
        var readingY = list.contentY
        verify(readingY > 120 && readingY < maxBefore - 80,
            "Expected readingY in middle of single turn: readingY=" + readingY + " maxBefore=" + maxBefore)

        // Stream finishes -> ChatMessageContent transitions from PlainText to Markdown + Code Repeater.
        fakeApi.messages = [u1, { "id": "a-s1", "conv_id": "conv-1", "parent_id": "u-s1", "role": "assistant", "content": longReply }]
        fakeEvents.eventReceived("chat.token", { "conv_id": "conv-1", "message_id": "a-s1", "done": true, "stats": { "tokens_per_second": 45 } })
        wait(320)

        verify(list.contentY > 100,
            "Scrolled-up user in single-turn chat was snapped to top on done! readingY=" + readingY + " now=" + list.contentY)
        verify(Math.abs(list.contentY - readingY) < 40,
            "Scrolled-up user position drifted on done: readingY=" + readingY + " now=" + list.contentY)
    }
}

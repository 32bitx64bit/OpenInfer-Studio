import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"

// Studio 2.0 Chat Workspace: collapsible conversation rail, clean streaming
// stage with inline branch switching & collapsible reasoning traces, inline
// reasoning/budget/audio pills, and docked 3-tab right inspector (Params with
// SliderSpin exact inputs, Loop & Ctx with LoopStackView, and Telemetry).
Item {
    id: page
    property var store
    property var api
    property var events

    signal openModels()
    signal configureModel(string modelId)
    signal openConsole(string modelId)

    property bool sidebarOpen: true
    property bool inspectorOpen: true
    property string inspectorTab: "params" // params | loop | telemetry
    property string convSearch: ""
    property bool showArchived: false

    property var conversations: []
    property var currentConv: null
    property var messages: []
    property var chain: []

    property bool generating: false
    property bool loadingModel: false
    property string waitingForModelId: ""
    property var pendingGeneration: null
    property string streamingId: ""
    property string streamContent: ""
    property string streamReasoning: ""
    property var lastStats: null
    property string errorText: ""
    property var expandedReasoning: ({})
    property string pendingAudioPath: ""
    property string pendingAudioName: ""
    property bool loadingSystemPrompt: false

    property var chatParams: ({
        "temperature": 0.7, "top_p": 0.95, "top_k": 40,
        "min_p": 0.05, "repeat_penalty": 1.05, "max_tokens": 4096,
        "reasoning_effort": "", "reasoning_budget": -1
    })

    readonly property var chatModels: rootModels()
    function rootModels() {
        return page.store ? page.store.chatModels() : []
    }

    readonly property var readyModelIds: {
        var m = {}
        var list = (page.store && page.store.instances) ? page.store.instances : []
        for (var i = 0; i < list.length; i++) {
            if (list[i] && (list[i].state === "ready" || list[i].state === "busy"))
                m[list[i].model_id] = true
        }
        return m
    }

    readonly property var activeModel: {
        if (!page.currentConv || !page.store) return null
        return page.store.modelById(page.currentConv.model_id)
    }

    readonly property var activeLoop: (page.activeModel && page.store) ? page.store.loopInfo(page.activeModel) : null

    readonly property string activeModelState: {
        if (!page.currentConv) return "Choose a model"
        if (page.loadingModel) return "Loading…"
        var st = page.store ? page.store.instanceState(page.currentConv.model_id) : ""
        if (!st) return "Not loaded"
        if (st === "ready" || st === "busy") return "Ready"
        return st
    }

    readonly property int selectedModelIndex: {
        if (!page.currentConv) return -1
        var list = page.chatModels
        for (var i = 0; i < list.length; i++) {
            if (list[i].id === page.currentConv.model_id) return i
        }
        return -1
    }

    function reasoningControl() {
        var m = page.activeModel
        if (!m || !m.metadata || !m.metadata.reasoning) return null
        var r = m.metadata.reasoning
        if (r && r.style && r.efforts && r.efforts.length > 0) return r
        return null
    }

    function reasoningOptions() {
        var r = reasoningControl()
        if (!r) return []
        var out = []
        for (var i = 0; i < r.efforts.length; i++) {
            var v = String(r.efforts[i])
            out.push({ "value": v, "label": v.charAt(0).toUpperCase() + v.slice(1) })
        }
        return out
    }

    function canAttachAudio() {
        return !!(page.store && page.store.experimentalAudio && page.activeModel
            && page.activeModel.ui_summary && page.activeModel.ui_summary.has_audio)
    }

    function filteredConversations() {
        var q = String(page.convSearch || "").trim().toLowerCase()
        return (page.conversations || []).filter(function(c) {
            if (!!c.archived !== page.showArchived) return false
            if (q !== "" && String(c.title || "").toLowerCase().indexOf(q) < 0) return false
            return true
        })
    }

    // ---- Conversation tree helpers ----
    function buildChain(leafId) {
        var byId = {}
        for (var i = 0; i < page.messages.length; i++) byId[page.messages[i].id] = page.messages[i]
        var out = []
        var cur = byId[leafId]
        var guard = 0
        while (cur && guard++ < 2000) {
            out.unshift(cur)
            cur = cur.parent_id ? byId[cur.parent_id] : null
        }
        return out
    }

    function latestLeaf() {
        if (page.messages.length === 0) return ""
        return page.messages[page.messages.length - 1].id
    }

    function branchSiblings(msg) {
        if (!msg) return []
        var pid = msg.parent_id || ""
        return page.messages.filter(function(m) {
            return (m.parent_id || "") === pid && m.role === msg.role
        })
    }

    function switchBranch(msg, delta) {
        var sibs = branchSiblings(msg)
        if (sibs.length <= 1) return
        var idx = 0
        for (var i = 0; i < sibs.length; i++) {
            if (sibs[i].id === msg.id) { idx = i; break }
        }
        var target = sibs[(idx + delta + sibs.length) % sibs.length]
        // Walk down to the newest descendant leaf of target so full thread shows.
        var cur = target.id
        for (var step = 0; step < 500; step++) {
            var child = null
            for (var j = page.messages.length - 1; j >= 0; j--) {
                if (page.messages[j].parent_id === cur) { child = page.messages[j]; break }
            }
            if (!child) break
            cur = child.id
        }
        page.chain = page.buildChain(cur)
    }

    property bool _pinningChat: false

    function reasoningExpanded(msgId) {
        return !!page.expandedReasoning[msgId]
    }

    function setReasoningExpanded(msgId, open) {
        var next = Object.assign({}, page.expandedReasoning)
        next[msgId] = !!open
        page.expandedReasoning = next
    }

    function toggleReasoning(msgId) {
        page.setReasoningExpanded(msgId, !page.reasoningExpanded(msgId))
    }

    function reasoningPreview(text) {
        if (!text) return ""
        var one = String(text).replace(/\s+/g, " ").trim()
        return one.length > 96 ? one.substring(0, 96) + "…" : one
    }

    // Pin to the last pixel of the last bubble (avoiding top-of-bubble jumps
    // when tall reasoning+answer messages grow or collapse).
    function pinChatToEnd() {
        if (page._pinningChat) return
        page._pinningChat = true
        Qt.callLater(function() {
            page._pinningChat = false
            if (!chatList || chatList.count < 1) return
            if (!(chatList.stickToEnd || page.generating)) return
            var maxY = chatList.lastMessageMaxY()
            if (maxY === undefined) {
                chatList.positionViewAtIndex(chatList.count - 1, ListView.End)
                maxY = chatList.lastMessageMaxY()
            }
            if (maxY !== undefined)
                chatList.contentY = maxY
            chatList.clampToLastMessage()
        })
    }

    // ---- Backend API ----
    function reload() {
        if (!page.api) return
        page.api.get("/api/v1/chat", function(st, data) {
            if (st !== 200 || !data) return
            page.conversations = data.conversations || []
            if (page.currentConv) {
                var found = null
                for (var i = 0; i < page.conversations.length; i++) {
                    if (page.conversations[i].id === page.currentConv.id) { found = page.conversations[i]; break }
                }
                if (found) {
                    page.currentConv = found
                } else {
                    page.currentConv = null
                    page.messages = []
                    page.chain = []
                }
            }
            if (!page.currentConv) {
                var vis = page.filteredConversations()
                if (vis.length > 0) page.selectConversation(vis[0])
            }
        })
    }

    function selectConversation(c) {
        if (!c) return
        page.currentConv = c
        page.errorText = ""
        page.lastStats = null
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        loadParamsFromConv(c)
        page.api.get("/api/v1/chat/" + c.id + "/messages", function(st, data) {
            if (st !== 200 || !page.currentConv || page.currentConv.id !== c.id) return
            page.messages = (data && data.messages) || []
            page.chain = page.buildChain(page.latestLeaf())
            scrollEndTimer.restart()
        })
    }

    function loadParamsFromConv(c) {
        var base = {
            "temperature": 0.7, "top_p": 0.95, "top_k": 40,
            "min_p": 0.05, "repeat_penalty": 1.05, "max_tokens": 4096,
            "reasoning_effort": "", "reasoning_budget": -1
        }
        if (c && c.params) {
            for (var k in c.params) base[k] = c.params[k]
        }
        var rc = reasoningControl()
        if (rc && !base.reasoning_effort && rc.default_effort)
            base.reasoning_effort = rc.default_effort
        page.chatParams = base
        page.loadingSystemPrompt = true
        systemPromptEdit.text = c ? (c.system || "") : ""
        page.loadingSystemPrompt = false
    }

    function updateParam(key, val) {
        var next = Object.assign({}, page.chatParams)
        next[key] = val
        if (key === "reasoning_budget" && val > 0 && Number(next.max_tokens) <= val)
            next.max_tokens = val + 2048
        page.chatParams = next
        saveParamsTimer.restart()
    }

    function newConversation() {
        var list = page.chatModels
        var preferredId = ""
        for (var i = 0; i < list.length; i++) {
            if (page.readyModelIds[list[i].id]) { preferredId = list[i].id; break }
        }
        if (!preferredId && list.length > 0) preferredId = list[0].id
        page.api.post("/api/v1/chat", { "title": "New chat", "model_id": preferredId }, function(st, data) {
            if ((st === 200 || st === 201) && data) {
                page.showArchived = false
                var conv = data.conversation || data
                page.reload()
                if (conv && conv.id) page.selectConversation(conv)
            }
        })
    }

    function setConversationModel(idx) {
        var list = page.chatModels
        if (idx < 0 || idx >= list.length) return
        var mid = list[idx].id
        if (!page.currentConv) {
            page.api.post("/api/v1/chat", { "title": "New chat", "model_id": mid }, function(st, data) {
                if ((st === 200 || st === 201) && data) {
                    page.reload()
                    var conv = data.conversation || data
                    if (conv && conv.id) page.selectConversation(conv)
                }
            })
            return
        }
        page.api.patch("/api/v1/chat/" + page.currentConv.id, { "model_id": mid }, function(st) {
            if (st === 200) {
                page.currentConv.model_id = mid
                page.currentConvChanged()
                page.loadParamsFromConv(page.currentConv)
            }
        })
    }

    function startWhenModelReady(body) {
        if (!page.currentConv) return
        var mid = page.currentConv.model_id
        if (!mid) {
            page.generating = false
            page.errorText = "Select a model before generating."
            return
        }
        var st = page.store ? page.store.instanceState(mid) : ""
        if (st === "ready" || st === "busy") {
            startGeneration(body)
            return
        }
        page.loadingModel = true
        page.waitingForModelId = mid
        page.pendingGeneration = body
        modelWaitTimer.restart()
        page.api.post("/api/v1/models/" + mid + "/load", {}, function(code, data) {
            if (code !== 202 && code !== 200) {
                page.generating = false
                page.loadingModel = false
                page.pendingGeneration = null
                page.waitingForModelId = ""
                modelWaitTimer.stop()
                page.errorText = "Auto-load failed: " + ((data && (data.detail || data.error)) || ("HTTP " + code))
            }
        })
    }

    function startGeneration(body) {
        if (!page.currentConv) return
        var cid = page.currentConv.id
        page.api.post("/api/v1/chat/" + cid + "/generate", body, function(st, data) {
            if (st !== 202 && st !== 200) {
                page.generating = false
                page.errorText = (data && (data.detail || data.error)) || ("HTTP " + st)
                return
            }
            if (data && data.message_id) beginStreamingMessage(data.message_id)
            else reloadMessagesTimer.restart()
        })
    }

    function beginStreamingMessage(msgId) {
        page.streamingId = msgId
        for (var i = 0; i < page.messages.length; i++) {
            if (page.messages[i].id === msgId) return
        }
        var msg = {
            "id": msgId, "conv_id": page.currentConv.id,
            "parent_id": page.chain.length > 0 ? page.chain[page.chain.length - 1].id : "",
            "role": "assistant", "content": "", "reasoning": "",
            "created_at": new Date().toISOString()
        }
        var msgs = page.messages.slice(); msgs.push(msg); page.messages = msgs
        var ch = page.chain.slice(); ch.push(msg); page.chain = ch
        scrollEndTimer.restart()
    }

    function send() {
        var text = composerInput.text.trim()
        var hasAudio = page.pendingAudioPath !== ""
        if ((!text && !hasAudio) || page.generating) return
        if (!page.currentConv) {
            newConversation()
            return
        }
        composerInput.text = ""
        page.errorText = ""
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        var parentId = page.chain.length > 0 ? page.chain[page.chain.length - 1].id : ""
        var body = { "parent_id": parentId, "content": text, "params": page.chatParams }
        if (hasAudio) {
            body.audio = { "path": page.pendingAudioPath, "name": page.pendingAudioName }
            page.pendingAudioPath = ""
            page.pendingAudioName = ""
        }
        startWhenModelReady(body)
    }

    function stopGeneration() {
        if (!page.currentConv) return
        page.api.post("/api/v1/chat/" + page.currentConv.id + "/stop", {}, function() {})
    }

    function regenerate(assistantMsg) {
        if (!page.currentConv || page.generating || !assistantMsg) return
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        startWhenModelReady({ "parent_id": assistantMsg.parent_id, "content": "", "params": page.chatParams })
    }

    function checkPendingLoad() {
        if (!page.loadingModel || !page.waitingForModelId) return
        var st = page.store ? page.store.instanceState(page.waitingForModelId) : ""
        if (st === "ready" || st === "busy") {
            var req = page.pendingGeneration
            page.pendingGeneration = null
            page.waitingForModelId = ""
            page.loadingModel = false
            modelWaitTimer.stop()
            if (req) startGeneration(req)
        } else if (st === "failed" || st === "crashed") {
            page.pendingGeneration = null
            page.waitingForModelId = ""
            page.loadingModel = false
            page.generating = false
            modelWaitTimer.stop()
            page.errorText = "Model failed to load. Click Load Config to inspect diagnostics."
        }
    }

    Connections {
        target: page.events
        function onEventReceived(name, payload) {
            if (!payload) return
            if (name === "chat.token" && page.currentConv && payload.conv_id === page.currentConv.id) {
                if (payload.error) {
                    page.errorText = payload.error
                    page.generating = false
                    page.streamingId = ""
                    reloadMessagesTimer.restart()
                    return
                }
                if (payload.snapshot !== undefined) page.streamContent = payload.snapshot
                else if (payload.delta) page.streamContent += payload.delta
                if (payload.reasoning_snapshot !== undefined) page.streamReasoning = payload.reasoning_snapshot
                else if (payload.reasoning_delta) page.streamReasoning += payload.reasoning_delta
                if ((payload.reasoning_delta || payload.reasoning_snapshot) && page.streamingId
                        && page.expandedReasoning[page.streamingId] === undefined)
                    page.setReasoningExpanded(page.streamingId, true)
                scrollEndTimer.restart()
                if (payload.done) {
                    page.generating = false
                    page.lastStats = payload.stats || null
                    reloadMessagesTimer.restart()
                }
            } else if (name === "chat.message" && page.currentConv && payload.conv_id === page.currentConv.id) {
                reloadMessagesTimer.restart()
            } else if (name === "instance.state_changed" && page.loadingModel) {
                Qt.callLater(page.checkPendingLoad)
            }
        }
    }

    Timer { id: modelWaitTimer; interval: 700; repeat: true; onTriggered: { if (page.store) page.store.refreshInstances(); page.checkPendingLoad() } }
    Timer { id: scrollEndTimer; interval: 40; onTriggered: page.pinChatToEnd() }
    Timer {
        id: reloadMessagesTimer; interval: 140
        onTriggered: {
            if (!page.currentConv || !page.api) return
            var cid = page.currentConv.id
            var keep = page.generating && page.streamingId !== ""
            page.api.get("/api/v1/chat/" + cid + "/messages", function(st, data) {
                if (st !== 200 || !page.currentConv || page.currentConv.id !== cid) return
                page.messages = (data && data.messages) || []
                page.chain = page.buildChain(page.latestLeaf())
                if (!keep) {
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                }
                scrollEndTimer.restart()
            })
        }
    }
    Timer {
        id: saveParamsTimer; interval: 400
        onTriggered: {
            if (!page.currentConv || !page.api) return
            page.api.patch("/api/v1/chat/" + page.currentConv.id, { "params": page.chatParams }, function() {})
        }
    }
    Timer {
        id: saveSystemTimer; interval: 400
        onTriggered: {
            if (!page.currentConv || !page.api) return
            page.api.patch("/api/v1/chat/" + page.currentConv.id, { "system": systemPromptEdit.text }, function(st) {
                if (st === 200) page.currentConv.system = systemPromptEdit.text
            })
        }
    }

    Shortcut { sequence: "Ctrl+N"; onActivated: page.newConversation() }
    Shortcut { sequence: "Escape"; enabled: page.generating; onActivated: page.stopGeneration() }

    FileDialog {
        id: audioDialog
        title: "Attach audio file"
        nameFilters: ["Audio files (*.wav *.mp3 *.flac *.ogg *.m4a)", "All files (*)"]
        onAccepted: {
            var p = String(selectedFile).replace(/^file:\/\//, "")
            if (Qt.platform.os === "windows" && /^\/[A-Za-z]:/.test(p)) p = p.substring(1)
            page.pendingAudioPath = p
            page.pendingAudioName = AppTheme.baseName(p)
        }
    }

    // Rename & Edit dialogs
    AppDialog {
        id: renameConvDialog
        property var targetConv: null
        title: "Rename conversation"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 360
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextField {
            id: renameConvField
            width: renameConvDialog.availableWidth
            text: renameConvDialog.targetConv ? renameConvDialog.targetConv.title : ""
        }
        onAccepted: if (targetConv) page.api.patch("/api/v1/chat/" + targetConv.id, { "title": renameConvField.text.trim() }, function() { page.reload() })
    }

    AppDialog {
        id: editMsgDialog
        property var targetMsg: null
        title: "Edit message (creates a new branch)"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 500
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextArea {
            id: editMsgArea
            width: editMsgDialog.availableWidth
            height: 150
            wrapMode: TextArea.Wrap
            text: editMsgDialog.targetMsg ? editMsgDialog.targetMsg.content : ""
        }
        onAccepted: if (targetMsg && !page.generating) {
            page.generating = true
            page.startWhenModelReady({ "parent_id": targetMsg.parent_id, "content": editMsgArea.text, "params": page.chatParams })
        }
    }

    ConfirmDialog {
        id: deleteConvDialog
        property var targetConv: null
        message: "Delete this conversation permanently?"
        confirmText: "Delete"
        onConfirmed: if (targetConv) page.api.del("/api/v1/chat/" + targetConv.id, function() {
            if (page.currentConv && page.currentConv.id === targetConv.id) {
                page.currentConv = null; page.messages = []; page.chain = []
            }
            page.reload()
        })
    }

    // ==================== MAIN 3-PANE CHAT LAYOUT ====================
    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ---- Left: Collapsible Conversation Sidebar ----
        Rectangle {
            visible: page.sidebarOpen
            Layout.preferredWidth: page.width < 1020 ? 224 : 256
            Layout.minimumWidth: 200
            Layout.fillHeight: true
            clip: true
            color: AppTheme.sidebar
            Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: AppTheme.border }

            ColumnLayout {
                anchors.fill: parent
                anchors.rightMargin: 1
                spacing: 0

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.margins: 10
                    spacing: 8
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        AppButton {
                            text: "+ New Chat"
                            primary: true
                            Layout.fillWidth: true
                            onClicked: page.newConversation()
                        }
                        FilterChip {
                            text: page.showArchived ? "Archived" : "Active"
                            active: page.showArchived
                            onClicked: page.showArchived = !page.showArchived
                        }
                    }
                    SearchField {
                        Layout.fillWidth: true
                        placeholderText: "Filter chats…"
                        onTextChanged: page.convSearch = text
                    }
                }

                Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: AppTheme.borderSubtle }

                ListView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    topMargin: 6
                    bottomMargin: 6
                    spacing: 2
                    model: page.filteredConversations()
                    boundsBehavior: Flickable.StopAtBounds
                    ScrollBar.vertical: ScrollBar {}

                    delegate: Item {
                        required property var modelData
                        readonly property bool isCurrent: !!(page.currentConv && page.currentConv.id === modelData.id)
                        width: ListView.view.width
                        height: 52

                        Rectangle {
                            anchors.fill: parent
                            anchors.leftMargin: 8; anchors.rightMargin: 8
                            radius: AppTheme.radiusSmall
                            color: isCurrent ? AppTheme.surfaceSelected
                                 : chHover.hovered ? AppTheme.surfaceHover : "transparent"
                            border.color: isCurrent ? Qt.alpha(AppTheme.accent, 0.35) : "transparent"
                            HoverHandler { id: chHover }

                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: page.selectConversation(modelData)
                            }

                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 10; anchors.rightMargin: 6
                                spacing: 4
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 1
                                    Label {
                                        text: modelData.title || "Untitled"
                                        color: AppTheme.text
                                        font.pixelSize: AppTheme.fontBody
                                        font.weight: isCurrent ? Font.DemiBold : Font.Normal
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Label {
                                        text: {
                                            var m = page.store ? page.store.modelById(modelData.model_id) : null
                                            return m ? (m.alias || m.id) : (modelData.model_id || "No model")
                                        }
                                        color: AppTheme.textFaint
                                        font.pixelSize: AppTheme.fontSmall
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }
                                Row {
                                    visible: chHover.hovered || isCurrent
                                    spacing: 2
                                    AppButton {
                                        text: "✎"; flat: true
                                        onClicked: { renameConvDialog.targetConv = modelData; renameConvField.text = modelData.title || ""; renameConvDialog.open() }
                                    }
                                    AppButton {
                                        text: "✕"; flat: true
                                        onClicked: { deleteConvDialog.targetConv = modelData; deleteConvDialog.open() }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ---- Center: Chat Stage ----
        Item {
            id: centerStage
            Layout.fillWidth: true
            Layout.minimumWidth: 320
            Layout.fillHeight: true
            clip: true

            ColumnLayout {
                anchors.fill: parent
                spacing: 0

            // Compact Chat Toolbar
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 46
                clip: true
                color: AppTheme.content
                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.borderSubtle }

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 12; anchors.rightMargin: 12
                    spacing: 8

                    AppButton {
                        text: page.sidebarOpen ? "◧" : "☰"
                        flat: true
                        onClicked: page.sidebarOpen = !page.sidebarOpen
                    }

                    AppComboBox {
                        id: modelCombo
                        Layout.preferredWidth: Math.min(280, Math.max(140, Math.round(centerStage.width * 0.36)))
                        Layout.minimumWidth: 120
                        model: page.chatModels
                        textRole: "alias"
                        subtitleRole: "quantization"
                        liveIds: page.readyModelIds
                        currentIndex: page.selectedModelIndex
                        onActivated: function(i) { page.setConversationModel(i) }
                    }

                    Tag {
                        text: page.activeModelState
                        tone: page.loadingModel ? AppTheme.info
                            : page.activeModelState === "Ready" ? AppTheme.success : AppTheme.warning
                    }

                    Tag {
                        visible: !!(page.activeLoop && page.activeLoop.is_looped)
                        text: page.activeLoop ? ("Looped " + page.activeLoop.loop_count + "× · " + page.activeLoop.effective_layers + "L") : ""
                        tone: AppTheme.loop
                    }

                    Item { Layout.fillWidth: true }

                    Label {
                        visible: page.lastStats !== null
                        text: page.lastStats
                            ? (AppTheme.tokensPerSec(page.lastStats.tokens_per_second)
                               + (page.lastStats.finish_reason === "length" ? " · truncated" : ""))
                            : ""
                        color: AppTheme.textDim
                        font.family: "monospace"
                        font.pixelSize: AppTheme.fontSmall
                    }

                    AppButton {
                        visible: !!(page.activeModel)
                        text: "Load Config…"
                        onClicked: if (page.activeModel) page.configureModel(page.activeModel.id)
                    }

                    FilterChip {
                        text: "Inspector"
                        active: page.inspectorOpen
                        onClicked: page.inspectorOpen = !page.inspectorOpen
                    }
                }
            }

            // Error banner
            Rectangle {
                visible: page.errorText !== ""
                Layout.fillWidth: true
                implicitHeight: errRow.implicitHeight + 14
                color: Qt.alpha(AppTheme.danger, 0.14)
                RowLayout {
                    id: errRow
                    anchors.fill: parent
                    anchors.margins: 7
                    anchors.leftMargin: 16; anchors.rightMargin: 12
                    Label {
                        text: page.errorText
                        color: AppTheme.danger
                        font.pixelSize: AppTheme.fontSmall
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                    }
                    AppButton { text: "Dismiss"; flat: true; onClicked: page.errorText = "" }
                }
            }

            // Messages Stream
            ListView {
                id: chatList
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                topMargin: 18
                bottomMargin: 18
                spacing: 16
                model: page.chain
                boundsBehavior: Flickable.StopAtBounds
                ScrollBar.vertical: ScrollBar {}

                property bool stickToEnd: true
                property bool _clamping: false

                function lastMessageMaxY() {
                    if (count < 1) return undefined
                    var last = itemAtIndex(count - 1)
                    if (!last || last.height <= 0) return undefined
                    return Math.max(originY, last.y + last.height + bottomMargin - height)
                }

                function clampToLastMessage() {
                    if (_clamping) return
                    var maxY = lastMessageMaxY()
                    if (maxY === undefined) return
                    if (contentY > maxY) {
                        _clamping = true
                        cancelFlick()
                        contentY = maxY
                        _clamping = false
                    }
                }

                function atLastMessage() {
                    var maxY = lastMessageMaxY()
                    if (maxY === undefined) return atYEnd
                    return contentY >= maxY - 1
                }

                onContentYChanged: clampToLastMessage()
                onContentHeightChanged: {
                    clampToLastMessage()
                    if (stickToEnd || page.generating) page.pinChatToEnd()
                }
                onCountChanged: if (stickToEnd || page.generating) page.pinChatToEnd()
                onHeightChanged: if (stickToEnd || page.generating) page.pinChatToEnd()
                onMovementEnded: stickToEnd = atLastMessage()

                EmptyState {
                    visible: page.chain.length === 0
                    anchors.centerIn: parent
                    width: Math.min(360, parent.width - 32)
                    icon: "◌"
                    title: page.chatModels.length === 0 ? "No chat models in your library" : "Start a local conversation"
                    hint: page.chatModels.length === 0
                        ? "Open Models → Hugging Face Hub to download a GGUF or looped model."
                        : "Everything runs locally through your managed llama-server instance."
                    actionText: page.chatModels.length === 0 ? "Browse Models" : ""
                    onActionTriggered: page.openModels()
                }

                delegate: Item {
                    id: msgWrap
                    required property var modelData
                    readonly property bool isUser: modelData.role === "user"
                    readonly property bool isStreamingThis: page.generating && page.streamingId === modelData.id
                    readonly property string shownContent: isStreamingThis ? page.streamContent : (modelData.content || "")
                    readonly property string shownReasoning: isStreamingThis ? page.streamReasoning : (modelData.reasoning || "")
                    readonly property var siblings: page.branchSiblings(modelData)
                    readonly property int branchPos: {
                        for (var i = 0; i < siblings.length; i++) if (siblings[i].id === modelData.id) return i + 1
                        return 1
                    }
                    readonly property bool reasoningOpen: page.reasoningExpanded(modelData.id)

                    width: chatList.width
                    implicitHeight: msgInner.implicitHeight
                    height: implicitHeight
                    onHeightChanged: if (ListView.view) ListView.view.forceLayout()

                    Item {
                        id: msgInner
                        width: Math.min(780, parent.width - 36)
                        anchors.horizontalCenter: parent.horizontalCenter
                        implicitHeight: msgCol.implicitHeight

                        ColumnLayout {
                            id: msgCol
                            width: parent.width
                            spacing: 6

                            // User bubble
                            Rectangle {
                                visible: msgWrap.isUser
                                Layout.alignment: Qt.AlignRight
                                Layout.maximumWidth: parent.width * 0.84
                                implicitWidth: Math.min(parent.width * 0.84, userTxt.implicitWidth + 28)
                                implicitHeight: userTxt.implicitHeight + 18
                                radius: AppTheme.radius
                                color: AppTheme.surface
                                border.color: AppTheme.border
                                TextEdit {
                                    id: userTxt
                                    anchors.fill: parent
                                    anchors.margins: 10
                                    readOnly: true
                                    selectByMouse: true
                                    wrapMode: TextEdit.Wrap
                                    color: AppTheme.text
                                    font.pixelSize: AppTheme.fontBody
                                    text: msgWrap.shownContent
                                }
                            }

                            // Inline collapsible reasoning (clean borderless style with
                            // collapsed preview and top + bottom collapse controls)
                            ColumnLayout {
                                id: reasoningBlock
                                visible: !msgWrap.isUser && msgWrap.shownReasoning !== ""
                                Layout.fillWidth: true
                                spacing: 4

                                Rectangle {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 1
                                    visible: msgWrap.reasoningOpen || opacity > 0.01
                                    opacity: msgWrap.reasoningOpen ? 1 : 0
                                    color: AppTheme.borderSubtle
                                    Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                }

                                // Top clickable header row (chevron + collapsed preview)
                                RowLayout {
                                    id: reasoningHeader
                                    Layout.fillWidth: true
                                    spacing: 6
                                    HoverHandler {
                                        id: rHeadHover
                                        cursorShape: Qt.PointingHandCursor
                                    }
                                    TapHandler {
                                        onTapped: page.toggleReasoning(modelData.id)
                                    }
                                    Label {
                                        topPadding: 3
                                        bottomPadding: 3
                                        text: (msgWrap.reasoningOpen ? "▾ " : "▸ ")
                                            + (msgWrap.isStreamingThis && msgWrap.shownContent === "" ? "Thinking…" : "Reasoning")
                                        color: rHeadHover.hovered ? AppTheme.textDim : AppTheme.textFaint
                                        font.pixelSize: AppTheme.fontSmall
                                        font.weight: Font.Medium
                                        Behavior on color { ColorAnimation { duration: AppTheme.motionFast } }
                                    }
                                    Label {
                                        visible: !msgWrap.reasoningOpen
                                        Layout.fillWidth: true
                                        topPadding: 3
                                        bottomPadding: 3
                                        text: page.reasoningPreview(msgWrap.shownReasoning)
                                        color: AppTheme.textFaint
                                        font.italic: true
                                        font.pixelSize: AppTheme.fontSmall
                                        elide: Text.ElideRight
                                    }
                                    Item { Layout.fillWidth: true; visible: msgWrap.reasoningOpen }
                                }

                                // Expanded reasoning body with subtle left rail (selectable text, no heavy box)
                                RowLayout {
                                    Layout.fillWidth: true
                                    visible: msgWrap.reasoningOpen || opacity > 0.01
                                    opacity: msgWrap.reasoningOpen ? 1 : 0
                                    spacing: 10
                                    Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }

                                    Rectangle {
                                        Layout.preferredWidth: 2
                                        Layout.fillHeight: true
                                        Layout.topMargin: 2
                                        Layout.bottomMargin: 2
                                        radius: 1
                                        color: AppTheme.border
                                    }

                                    TextEdit {
                                        Layout.fillWidth: true
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextEdit.Wrap
                                        padding: 0
                                        topPadding: 2
                                        bottomPadding: 2
                                        color: AppTheme.textDim
                                        font.pixelSize: AppTheme.fontSmall
                                        text: msgWrap.shownReasoning
                                    }
                                }

                                // Bottom collapse button so long reasoning traces can be closed without scrolling back up
                                RowLayout {
                                    Layout.fillWidth: true
                                    visible: msgWrap.reasoningOpen || opacity > 0.01
                                    opacity: msgWrap.reasoningOpen ? 1 : 0
                                    spacing: 6
                                    Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                    HoverHandler {
                                        id: rFootHover
                                        cursorShape: Qt.PointingHandCursor
                                    }
                                    TapHandler {
                                        onTapped: {
                                            page.toggleReasoning(modelData.id)
                                            chatList.stickToEnd = true
                                            page.pinChatToEnd()
                                        }
                                    }
                                    Label {
                                        topPadding: 3
                                        bottomPadding: 3
                                        text: "▴ Collapse reasoning"
                                        color: rFootHover.hovered ? AppTheme.textDim : AppTheme.textFaint
                                        font.pixelSize: AppTheme.fontSmall
                                        font.weight: Font.Medium
                                        Behavior on color { ColorAnimation { duration: AppTheme.motionFast } }
                                    }
                                    Item { Layout.fillWidth: true }
                                }

                                Rectangle {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 1
                                    Layout.topMargin: 2
                                    visible: msgWrap.reasoningOpen || opacity > 0.01
                                    opacity: msgWrap.reasoningOpen ? 1 : 0
                                    color: AppTheme.borderSubtle
                                    Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                }
                            }

                            // Streaming indicator while waiting for answer tokens
                            RowLayout {
                                Layout.fillWidth: true
                                visible: !msgWrap.isUser && msgWrap.isStreamingThis && msgWrap.shownContent === ""
                                spacing: 6
                                BusyIndicator { running: true; implicitWidth: 16; implicitHeight: 16 }
                                Label {
                                    text: msgWrap.shownReasoning !== "" ? "Thinking…" : "Waiting for first token…"
                                    color: AppTheme.textFaint
                                    font.italic: true
                                    font.pixelSize: AppTheme.fontSmall
                                }
                            }

                            // Assistant markdown + code content
                            ChatMessageContent {
                                visible: !msgWrap.isUser && msgWrap.shownContent !== ""
                                Layout.fillWidth: true
                                content: msgWrap.shownContent
                                streaming: msgWrap.isStreamingThis
                            }

                            // Action row with INLINE branch switcher (‹ 1 / 2 ›)
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Item { visible: msgWrap.isUser; Layout.fillWidth: true }

                                // Inline branch pill
                                Rectangle {
                                    visible: msgWrap.siblings.length > 1
                                    implicitHeight: 24
                                    implicitWidth: branchRow.implicitWidth + 8
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.surface
                                    border.color: AppTheme.border
                                    RowLayout {
                                        id: branchRow
                                        anchors.centerIn: parent
                                        spacing: 2
                                        AppButton { text: "‹"; flat: true; onClicked: page.switchBranch(modelData, -1) }
                                        Label {
                                            text: msgWrap.branchPos + " / " + msgWrap.siblings.length
                                            color: AppTheme.textDim
                                            font.family: "monospace"
                                            font.pixelSize: AppTheme.fontSmall
                                        }
                                        AppButton { text: "›"; flat: true; onClicked: page.switchBranch(modelData, 1) }
                                    }
                                }

                                AppButton {
                                    text: "Copy"; flat: true
                                    onClicked: if (page.store) page.store.copyText(msgWrap.shownContent, "Copied message")
                                }
                                AppButton {
                                    visible: msgWrap.isUser && !page.generating
                                    text: "Edit"; flat: true
                                    onClicked: { editMsgDialog.targetMsg = modelData; editMsgArea.text = modelData.content || ""; editMsgDialog.open() }
                                }
                                AppButton {
                                    visible: !msgWrap.isUser && !page.generating
                                    text: "Regenerate"; flat: true
                                    onClicked: page.regenerate(modelData)
                                }
                                Item { visible: !msgWrap.isUser; Layout.fillWidth: true }
                            }
                        }
                    }
                }
            }

            // Clean Composer Bar with inline power pills
            Item {
                Layout.fillWidth: true
                implicitHeight: composerCard.implicitHeight + 24

                Rectangle {
                    id: composerCard
                    width: Math.min(780, parent.width - 36)
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 12
                    implicitHeight: compCol.implicitHeight + 20
                    radius: AppTheme.radius
                    color: AppTheme.surface
                    border.color: composerInput.activeFocus ? AppTheme.borderFocus : AppTheme.border

                    ColumnLayout {
                        id: compCol
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 8

                        // Pending audio attachment chip
                        RowLayout {
                            visible: page.pendingAudioPath !== ""
                            Layout.fillWidth: true
                            Tag { text: "Audio: " + page.pendingAudioName; tone: AppTheme.info }
                            AppButton { text: "✕"; flat: true; onClicked: { page.pendingAudioPath = ""; page.pendingAudioName = "" } }
                            Item { Layout.fillWidth: true }
                        }

                        ScrollView {
                            Layout.fillWidth: true
                            Layout.preferredHeight: Math.min(140, Math.max(46, composerInput.contentHeight + 8))
                            clip: true
                            TextArea {
                                id: composerInput
                                placeholderText: page.activeModel
                                    ? ("Message " + (page.activeModel.alias || page.activeModel.id) + "… (Enter to send, Shift+Enter newline)")
                                    : "Select or create a conversation…"
                                wrapMode: TextArea.Wrap
                                selectByMouse: true
                                color: AppTheme.text
                                font.pixelSize: AppTheme.fontBody
                                background: null
                                Keys.onReturnPressed: function(ev) {
                                    if (ev.modifiers & Qt.ShiftModifier) {
                                        ev.accepted = false
                                    } else {
                                        ev.accepted = true
                                        page.send()
                                    }
                                }
                            }
                        }

                        Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: AppTheme.borderSubtle }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6

                            // Inline Reasoning Effort pill
                            AppComboBox {
                                visible: page.reasoningOptions().length > 0
                                Layout.preferredWidth: 148
                                implicitHeight: 28
                                model: page.reasoningOptions()
                                textRole: "label"
                                currentIndex: {
                                    var opts = page.reasoningOptions()
                                    var cur = page.chatParams.reasoning_effort || ""
                                    for (var i = 0; i < opts.length; i++) if (opts[i].value === cur) return i
                                    return 0
                                }
                                onActivated: function(i) {
                                    var opts = page.reasoningOptions()
                                    if (i >= 0 && i < opts.length) page.updateParam("reasoning_effort", opts[i].value)
                                }
                            }

                            // Inline Reasoning Budget chip
                            FilterChip {
                                visible: page.reasoningOptions().length > 0
                                text: "Budget: " + (page.chatParams.reasoning_budget > 0 ? page.chatParams.reasoning_budget + " tok" : "Unlimited")
                                active: page.chatParams.reasoning_budget > 0
                                onClicked: {
                                    var steps = [-1, 1024, 2048, 4096, 8192]
                                    var idx = steps.indexOf(page.chatParams.reasoning_budget)
                                    page.updateParam("reasoning_budget", steps[(idx + 1) % steps.length])
                                }
                            }

                            // Experimental Audio attachment button
                            AppButton {
                                visible: page.canAttachAudio()
                                text: "+ Audio"
                                flat: true
                                onClicked: audioDialog.open()
                            }

                            Item { Layout.fillWidth: true }

                            AppButton {
                                visible: page.generating
                                text: "Stop"
                                danger: true
                                onClicked: page.stopGeneration()
                            }
                            AppButton {
                                visible: !page.generating
                                text: "Send ↵"
                                primary: true
                                enabled: composerInput.text.trim() !== "" || page.pendingAudioPath !== ""
                                onClicked: page.send()
                            }
                        }
                    }
                }
            }
            }
        }

        // ---- Right: Collapsible 3-Tab Chat & Loop Inspector ----
        Rectangle {
            visible: page.inspectorOpen
            Layout.preferredWidth: page.width < 1020 ? 276 : 312
            Layout.minimumWidth: 250
            Layout.fillHeight: true
            clip: true
            color: AppTheme.sidebar
            Rectangle { anchors.left: parent.left; width: 1; height: parent.height; color: AppTheme.border }

            ColumnLayout {
                anchors.fill: parent
                anchors.leftMargin: 1
                spacing: 0

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 46
                    color: AppTheme.content
                    Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.borderSubtle }
                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10; anchors.rightMargin: 10
                        spacing: 6
                        SegmentedControl {
                            Layout.fillWidth: true
                            items: [
                                { "id": "params",    "label": "Params" },
                                { "id": "loop",      "label": page.activeLoop ? "Loop & Ctx" : "Model" },
                                { "id": "telemetry", "label": "Live" }
                            ]
                            currentId: page.inspectorTab
                            onSelected: function(id) { page.inspectorTab = id }
                        }
                    }
                }

                Flickable {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    contentWidth: width
                    contentHeight: inspCol.implicitHeight + 28
                    clip: true
                    boundsBehavior: Flickable.StopAtBounds
                    ScrollBar.vertical: ScrollBar {}

                    ColumnLayout {
                        id: inspCol
                        x: 14; y: 14
                        width: parent.width - 28
                        spacing: 12

                        // TAB: PARAMS
                        ColumnLayout {
                            visible: page.inspectorTab === "params"
                            Layout.fillWidth: true
                            spacing: 12

                            FormField {
                                Layout.fillWidth: true
                                label: "System Prompt"
                                AppTextArea {
                                    id: systemPromptEdit
                                    width: parent.width
                                    height: 96
                                    wrapMode: TextArea.Wrap
                                    placeholderText: "You are a helpful local assistant…"
                                    enabled: page.currentConv !== null
                                    onTextChanged: if (!page.loadingSystemPrompt) saveSystemTimer.restart()
                                }
                            }

                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Temperature"; from: 0; to: 2; stepSize: 0.05; decimals: 2
                                value: page.chatParams.temperature
                                onEdited: function(v) { page.updateParam("temperature", v) }
                            }
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Top-p"; from: 0; to: 1; stepSize: 0.01; decimals: 2
                                value: page.chatParams.top_p
                                onEdited: function(v) { page.updateParam("top_p", v) }
                            }
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Top-k"; from: 0; to: 200; stepSize: 1; decimals: 0
                                value: page.chatParams.top_k
                                onEdited: function(v) { page.updateParam("top_k", v) }
                            }
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Min-p"; from: 0; to: 1; stepSize: 0.01; decimals: 2
                                value: page.chatParams.min_p
                                onEdited: function(v) { page.updateParam("min_p", v) }
                            }
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Repeat Penalty"; from: 0.5; to: 2; stepSize: 0.05; decimals: 2
                                value: page.chatParams.repeat_penalty
                                onEdited: function(v) { page.updateParam("repeat_penalty", v) }
                            }
                            SliderSpin {
                                Layout.fillWidth: true
                                label: "Max Output Tokens"; from: 64; to: 65536; stepSize: 64; decimals: 0
                                value: page.chatParams.max_tokens
                                onEdited: function(v) { page.updateParam("max_tokens", v) }
                            }
                        }

                        // TAB: LOOP & MODEL
                        ColumnLayout {
                            visible: page.inspectorTab === "loop"
                            Layout.fillWidth: true
                            spacing: 10

                            LoopStackView {
                                Layout.fillWidth: true
                                loop: page.activeLoop
                                arch: page.activeModel ? (page.activeModel.architecture || "") : ""
                            }

                            Card {
                                visible: page.activeModel !== null
                                Layout.fillWidth: true
                                implicitHeight: mInfoCol.implicitHeight + 20
                                ColumnLayout {
                                    id: mInfoCol
                                    anchors.fill: parent
                                    anchors.margins: 10
                                    spacing: 6
                                    Label { text: "Model Details"; color: AppTheme.text; font.weight: Font.DemiBold }
                                    Label { text: "Arch: " + (page.activeModel ? (page.activeModel.architecture || "—") : "—"); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    Label { text: "Quant: " + (page.activeModel ? (page.activeModel.quantization || "—") : "—"); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    Label { text: "Size: " + AppTheme.bytes(page.activeModel ? page.activeModel.size_bytes : 0); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    Label { text: "Max Ctx: " + (page.activeModel && page.activeModel.context_length > 0 ? page.activeModel.context_length : "default"); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    AppButton {
                                        Layout.fillWidth: true
                                        text: "Configure in Load Studio…"
                                        onClicked: if (page.activeModel) page.configureModel(page.activeModel.id)
                                    }
                                }
                            }
                        }

                        // TAB: TELEMETRY
                        ColumnLayout {
                            visible: page.inspectorTab === "telemetry"
                            Layout.fillWidth: true
                            spacing: 10

                            Card {
                                Layout.fillWidth: true
                                implicitHeight: telCol.implicitHeight + 20
                                ColumnLayout {
                                    id: telCol
                                    anchors.fill: parent
                                    anchors.margins: 10
                                    spacing: 6
                                    readonly property var inst: (page.activeModel && page.store) ? page.store.instancesByModel[page.activeModel.id] : null
                                    Label { text: "Live Instance"; color: AppTheme.text; font.weight: Font.DemiBold }
                                    Label { text: "State: " + (telCol.inst ? telCol.inst.state : "unloaded"); color: telCol.inst ? AppTheme.stateColor(telCol.inst.state) : AppTheme.textFaint; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    Label { text: "Runtime: " + (telCol.inst ? (telCol.inst.runtime_id || "—") : "—"); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; elide: Text.ElideRight; Layout.fillWidth: true }
                                    Label { text: "Port: " + (telCol.inst && telCol.inst.port > 0 ? "127.0.0.1:" + telCol.inst.port : "—"); color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    Label { text: "Last speed: " + (page.lastStats ? AppTheme.tokensPerSec(page.lastStats.tokens_per_second) : "—"); color: AppTheme.success; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                                    AppButton {
                                        Layout.fillWidth: true
                                        visible: page.activeModel !== null
                                        text: "Open Live Instance Console"
                                        onClicked: if (page.activeModel) page.openConsole(page.activeModel.id)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Component.onCompleted: reload()
}

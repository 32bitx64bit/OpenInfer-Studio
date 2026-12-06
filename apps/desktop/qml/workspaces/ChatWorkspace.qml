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
    signal openToolsSettings()

    property bool sidebarOpen: true
    property bool inspectorOpen: true
    property string inspectorTab: "params" // params | tools | loop | telemetry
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
    property var expandedTools: ({})
    property var liveToolCalls: ({})
    property var pendingApprovalList: []
    property string pendingAudioPath: ""
    property string pendingAudioName: ""
    property bool loadingSystemPrompt: false

    property var chatParams: ({
        "temperature": 0.7, "top_p": 0.95, "top_k": 40,
        "min_p": 0.05, "repeat_penalty": 1.05, "max_tokens": 4096,
        "reasoning_effort": "", "reasoning_budget": -1,
        "tools_enabled": true
    })

    readonly property bool convToolsOn: page.chatParams.tools_enabled !== false

    readonly property var toolResultsByCallId: {
        var map = {}
        var ch = page.chain || []
        for (var i = 0; i < ch.length; i++) {
            var m = ch[i]
            if (m && m.role === "tool" && m.tool_call_id) {
                var st = m.stats || {}
                map[m.tool_call_id] = {
                    "call_id": m.tool_call_id,
                    "name": m.tool_name || "",
                    "output": m.content || "",
                    "source": st.source || "",
                    "server_name": st.server_name || "",
                    "is_error": !!st.is_error,
                    "denied": !!st.denied,
                    "duration_ms": Number(st.duration_ms || 0),
                    "status": st.status || (st.denied ? "denied" : (st.is_error ? "error" : "done")),
                    "requires_approval": false
                }
            }
        }
        var live = page.liveToolCalls || {}
        for (var cid in live) {
            if (!Object.prototype.hasOwnProperty.call(live, cid)) continue
            var prev = map[cid] || {}
            map[cid] = Object.assign({}, prev, live[cid])
        }
        return map
    }

    readonly property var visibleChain: {
        var ch = page.chain || []
        var ownedCallIds = {}
        for (var i = 0; i < ch.length; i++) {
            var m = ch[i]
            if (m && m.role === "assistant" && m.tool_calls && m.tool_calls.length > 0) {
                for (var j = 0; j < m.tool_calls.length; j++) {
                    if (m.tool_calls[j] && m.tool_calls[j].id)
                        ownedCallIds[m.tool_calls[j].id] = true
                }
            }
        }
        var out = []
        for (var k = 0; k < ch.length; k++) {
            var msg = ch[k]
            if (msg && msg.role === "tool" && msg.tool_call_id && ownedCallIds[msg.tool_call_id])
                continue
            out.push(msg)
        }
        return out
    }

    // Persistent ID-keyed model + lookup map so message reloads update bubbles
    // in place without destroying delegates or resetting scroll position to 0.
    ListModel { id: visibleChainModel }
    property var visibleMessagesById: ({})
    property int _reloadSeq: 0

    onVisibleChainChanged: page.syncVisibleChainModel()

    function syncVisibleChainModel() {
        var list = page.visibleChain || []
        var byId = {}
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].id)
                byId[list[i].id] = list[i]
        }
        page.visibleMessagesById = byId

        var idx = 0
        while (idx < list.length) {
            var wantId = list[idx] ? String(list[idx].id || "") : ""
            if (idx < visibleChainModel.count) {
                var curId = visibleChainModel.get(idx).msgId
                if (curId === wantId) {
                    idx++
                    continue
                }
                var foundAt = -1
                for (var k = idx + 1; k < visibleChainModel.count; k++) {
                    if (visibleChainModel.get(k).msgId === wantId) { foundAt = k; break }
                }
                if (foundAt >= 0) {
                    visibleChainModel.remove(idx, foundAt - idx)
                    idx++
                    continue
                }
                var appearsLater = false
                for (var m = idx + 1; m < list.length; m++) {
                    if (list[m] && String(list[m].id || "") === curId) { appearsLater = true; break }
                }
                if (appearsLater) {
                    visibleChainModel.insert(idx, { "msgId": wantId })
                    idx++
                    continue
                }
                visibleChainModel.setProperty(idx, "msgId", wantId)
                idx++
            } else {
                visibleChainModel.append({ "msgId": wantId })
                idx++
            }
        }
        if (visibleChainModel.count > list.length) {
            visibleChainModel.remove(list.length, visibleChainModel.count - list.length)
        }
    }

    // Commit live streamed text into the in-memory message immediately on done
    // so the bubble never collapses/flashes empty while waiting for /messages.
    function commitStreamedMessage(msgId, content, reasoning, stats) {
        if (!msgId) return
        var updated = false
        var msgs = (page.messages || []).slice()
        for (var i = 0; i < msgs.length; i++) {
            if (msgs[i] && msgs[i].id === msgId) {
                var copy = Object.assign({}, msgs[i])
                if (content !== "") copy.content = content
                if (reasoning !== "") copy.reasoning = reasoning
                if (stats) copy.stats = stats
                msgs[i] = copy
                updated = true
                break
            }
        }
        if (!updated) return
        page.messages = msgs
        var ch = (page.chain || []).slice()
        for (var j = 0; j < ch.length; j++) {
            if (ch[j] && ch[j].id === msgId) {
                var chCopy = Object.assign({}, ch[j])
                if (content !== "") chCopy.content = content
                if (reasoning !== "") chCopy.reasoning = reasoning
                if (stats) chCopy.stats = stats
                ch[j] = chCopy
                break
            }
        }
        page.chain = ch
    }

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

    function toolExpanded(callId) {
        return !!page.expandedTools[callId]
    }

    function setToolExpanded(callId, open) {
        var next = Object.assign({}, page.expandedTools)
        next[callId] = !!open
        page.expandedTools = next
    }

    function toggleTool(callId) {
        page.setToolExpanded(callId, !page.toolExpanded(callId))
    }

    function prettyArgs(raw) {
        if (!raw) return "{}"
        try {
            return JSON.stringify(JSON.parse(String(raw)), null, 2)
        } catch (e) {
            return String(raw)
        }
    }

    function toolStatusLabel(st) {
        if (st === "pending_approval") return "Approval required"
        if (st === "running") return "Running…"
        if (st === "denied") return "Denied"
        if (st === "error") return "Error"
        if (st === "done") return "Done"
        return "Called"
    }

    function toolStatusTone(st) {
        if (st === "pending_approval") return AppTheme.warning
        if (st === "running") return AppTheme.info
        if (st === "denied" || st === "error") return AppTheme.danger
        if (st === "done") return AppTheme.success
        return AppTheme.textFaint
    }

    function approveTool(callId, approved, allowSession) {
        if (!page.currentConv || !page.api || !callId) return
        var cid = page.currentConv.id
        var nextLive = Object.assign({}, page.liveToolCalls)
        if (nextLive[callId]) {
            nextLive[callId] = Object.assign({}, nextLive[callId], {
                "requires_approval": false,
                "status": approved ? "running" : "denied"
            })
            page.liveToolCalls = nextLive
        }
        page.pendingApprovalList = (page.pendingApprovalList || []).filter(function(p) { return p.call_id !== callId })
        page.api.post("/api/v1/chat/" + cid + "/tools/" + callId + "/approve", {
            "approved": !!approved,
            "allow_session": !!allowSession
        }, function(st, data) {
            if (st !== 200 && page.store) {
                page.store.toast((data && (data.detail || data.error)) || "Failed to send tool decision", "error")
            }
        })
    }

    function reasoningPreview(text) {
        if (!text) return ""
        var one = String(text).replace(/\s+/g, " ").trim()
        return one.length > 96 ? one.substring(0, 96) + "…" : one
    }

    // Pin to the exact bottom of the messages Flickable when stickToEnd is active.
    function pinChatToEnd() {
        if (page._pinningChat) return
        page._pinningChat = true
        Qt.callLater(function() {
            page._pinningChat = false
            if (!chatList || !chatList.stickToEnd || chatVBar.pressed || chatList.draggingVertically) return
            chatList.scrollToEnd()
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
        var switching = !page.currentConv || page.currentConv.id !== c.id
        var seq = ++page._reloadSeq
        page.currentConv = c
        page.errorText = ""
        page.lastStats = null
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        page.liveToolCalls = ({})
        page.pendingApprovalList = []
        if (switching) {
            page.messages = []
            page.chain = []
            visibleChainModel.clear()
            page.visibleMessagesById = ({})
        }
        chatList.stickToEnd = true
        if (page.store && page.store.toolsCatalog && page.store.toolsCatalog.pending_approvals) {
            var pend = []
            var allP = page.store.toolsCatalog.pending_approvals
            for (var pi = 0; pi < allP.length; pi++) {
                if (allP[pi] && allP[pi].conv_id === c.id) pend.push(allP[pi])
            }
            page.pendingApprovalList = pend
        }
        loadParamsFromConv(c)
        page.api.get("/api/v1/chat/" + c.id + "/messages", function(st, data) {
            if (st !== 200 || !page.currentConv || page.currentConv.id !== c.id || seq !== page._reloadSeq) return
            page.messages = (data && data.messages) || []
            page.chain = page.buildChain(page.latestLeaf())
            chatList.stickToEnd = true
            page.pinChatToEnd()
            scrollEndTimer.restart()
        })
    }

    function loadParamsFromConv(c) {
        var base = {
            "temperature": 0.7, "top_p": 0.95, "top_k": 40,
            "min_p": 0.05, "repeat_penalty": 1.05, "max_tokens": 4096,
            "reasoning_effort": "", "reasoning_budget": -1,
            "tools_enabled": true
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
            if (page.messages[i].id === msgId) {
                if (chatList.stickToEnd) scrollEndTimer.restart()
                return
            }
        }
        var msg = {
            "id": msgId, "conv_id": page.currentConv.id,
            "parent_id": page.chain.length > 0 ? page.chain[page.chain.length - 1].id : "",
            "role": "assistant", "content": "", "reasoning": "",
            "created_at": new Date().toISOString()
        }
        var msgs = page.messages.slice(); msgs.push(msg); page.messages = msgs
        var ch = page.chain.slice(); ch.push(msg); page.chain = ch
        if (chatList.stickToEnd) {
            page.pinChatToEnd()
            scrollEndTimer.restart()
        }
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
        page._reloadSeq++
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        chatList.stickToEnd = true
        page.pinChatToEnd()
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
        page._reloadSeq++
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        chatList.stickToEnd = true
        page.pinChatToEnd()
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
                    page._reloadSeq++
                    page.generating = false
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                    page.pendingApprovalList = []
                    reloadMessagesTimer.restart()
                    return
                }
                if (payload.message_id && !page.streamingId && page.generating)
                    page.beginStreamingMessage(payload.message_id)
                if (payload.snapshot !== undefined) page.streamContent = payload.snapshot
                else if (payload.delta) page.streamContent += payload.delta
                if (payload.reasoning_snapshot !== undefined) page.streamReasoning = payload.reasoning_snapshot
                else if (payload.reasoning_delta) page.streamReasoning += payload.reasoning_delta
                if ((payload.reasoning_delta || payload.reasoning_snapshot) && page.streamingId
                        && page.expandedReasoning[page.streamingId] === undefined)
                    page.setReasoningExpanded(page.streamingId, true)
                if (chatList.stickToEnd) scrollEndTimer.restart()
                if (payload.done) {
                    var doneId = page.streamingId || payload.message_id || ""
                    page._reloadSeq++
                    page.commitStreamedMessage(doneId, page.streamContent, page.streamReasoning, payload.stats || null)
                    page.generating = false
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                    page.pendingApprovalList = []
                    page.lastStats = payload.stats || null
                    if (chatList.stickToEnd) {
                        page.pinChatToEnd()
                        scrollEndTimer.restart()
                    }
                    reloadMessagesTimer.restart()
                }
            } else if (name === "chat.message" && page.currentConv && payload.conv_id === page.currentConv.id) {
                if (payload.streaming && payload.message && payload.message.id) {
                    if (page.streamingId && page.streamingId !== payload.message.id) {
                        page.commitStreamedMessage(page.streamingId, page.streamContent, page.streamReasoning, null)
                    }
                    page.streamContent = ""
                    page.streamReasoning = ""
                    page.beginStreamingMessage(payload.message.id)
                }
                reloadMessagesTimer.restart()
            } else if (name === "chat.tool_call" && page.currentConv && payload.conv_id === page.currentConv.id && payload.call_id) {
                var nextTC = Object.assign({}, page.liveToolCalls)
                nextTC[payload.call_id] = Object.assign({}, nextTC[payload.call_id] || {}, payload)
                page.liveToolCalls = nextTC
                if (payload.requires_approval) {
                    page.setToolExpanded(payload.call_id, true)
                    var filt = (page.pendingApprovalList || []).filter(function(p) { return p.call_id !== payload.call_id })
                    filt.push(payload)
                    page.pendingApprovalList = filt
                } else {
                    page.pendingApprovalList = (page.pendingApprovalList || []).filter(function(p) { return p.call_id !== payload.call_id })
                }
                reloadMessagesTimer.restart()
                if (chatList.stickToEnd) scrollEndTimer.restart()
            } else if (name === "chat.tool_result" && page.currentConv && payload.conv_id === page.currentConv.id && payload.call_id) {
                var nextTR = Object.assign({}, page.liveToolCalls)
                nextTR[payload.call_id] = Object.assign({}, nextTR[payload.call_id] || {}, payload, { "requires_approval": false })
                page.liveToolCalls = nextTR
                page.pendingApprovalList = (page.pendingApprovalList || []).filter(function(p) { return p.call_id !== payload.call_id })
                reloadMessagesTimer.restart()
                if (chatList.stickToEnd) scrollEndTimer.restart()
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
            var seq = ++page._reloadSeq
            page.api.get("/api/v1/chat/" + cid + "/messages", function(st, data) {
                if (st !== 200 || !page.currentConv || page.currentConv.id !== cid || seq !== page._reloadSeq) return
                var fetched = (data && data.messages) ? data.messages.slice() : []
                var keepStream = page.generating && page.streamingId !== ""
                if (keepStream) {
                    var hasStreamMsg = false
                    for (var i = 0; i < fetched.length; i++) {
                        if (fetched[i] && fetched[i].id === page.streamingId) { hasStreamMsg = true; break }
                    }
                    if (!hasStreamMsg) {
                        var parentId = fetched.length > 0 ? fetched[fetched.length - 1].id : ""
                        fetched.push({
                            "id": page.streamingId, "conv_id": cid, "parent_id": parentId,
                            "role": "assistant", "content": "", "reasoning": "",
                            "created_at": new Date().toISOString()
                        })
                    }
                }
                page.messages = fetched
                page.chain = page.buildChain(page.latestLeaf())
                if (!keepStream) {
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                }
                if (chatList.stickToEnd) scrollEndTimer.restart()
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
            page._reloadSeq++
            page.generating = true
            page.streamingId = ""
            page.streamContent = ""
            page.streamReasoning = ""
            chatList.stickToEnd = true
            page.pinChatToEnd()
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

            // Error banner (height-capped and scrollable so large tool/server errors never crowd out the chat)
            Rectangle {
                id: chatErrorBanner
                objectName: "chatErrorBanner"
                visible: page.errorText !== ""
                Layout.fillWidth: true
                readonly property int maxBannerHeight: Math.min(180, Math.max(72, Math.floor(centerStage.height * 0.32)))
                Layout.preferredHeight: Math.min(maxBannerHeight, Math.max(46, errEdit.contentHeight + 16))
                Layout.maximumHeight: maxBannerHeight
                clip: true
                color: Qt.alpha(AppTheme.danger, 0.14)
                Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Qt.alpha(AppTheme.danger, 0.35) }
                RowLayout {
                    id: errRow
                    anchors.fill: parent
                    anchors.topMargin: 7
                    anchors.bottomMargin: 7
                    anchors.leftMargin: 16
                    anchors.rightMargin: 12
                    spacing: 8
                    Flickable {
                        id: errFlick
                        objectName: "chatErrorFlick"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        contentWidth: width
                        contentHeight: errEdit.contentHeight
                        interactive: contentHeight > height
                        clip: true
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: ScrollBar {
                            policy: errFlick.contentHeight > errFlick.height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff
                        }
                        TextEdit {
                            id: errEdit
                            objectName: "chatErrorText"
                            width: errFlick.width
                            rightPadding: 14
                            y: contentHeight < errFlick.height ? Math.floor((errFlick.height - contentHeight) / 2) : 0
                            text: page.errorText
                            color: AppTheme.danger
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: TextEdit.Wrap
                            readOnly: true
                            selectByMouse: true
                            onTextChanged: errFlick.contentY = 0
                        }
                    }
                    RowLayout {
                        Layout.alignment: Qt.AlignTop
                        spacing: 4
                        AppButton {
                            objectName: "chatErrorCopy"
                            text: "Copy"
                            flat: true
                            onClicked: if (page.store) page.store.copyText(page.errorText, "Copied error")
                        }
                        AppButton {
                            objectName: "chatErrorDismiss"
                            text: "Dismiss"
                            flat: true
                            onClicked: page.errorText = ""
                        }
                    }
                }
            }

            // Messages Stream (exact-height Flickable + Column backed by an in-place
            // reconciled ListModel so reloads never destroy delegates or reset scroll to 0)
            Item {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true

                Flickable {
                    id: chatList
                    objectName: "chatMessageList"
                    anchors.fill: parent
                    clip: true
                    contentWidth: width
                    contentHeight: msgColumn.height + padTop + padBottom
                    boundsBehavior: Flickable.StopAtBounds
                    flickableDirection: Flickable.VerticalFlick
                    ScrollBar.vertical: ScrollBar {
                        id: chatVBar
                        onPressedChanged: if (!pressed && chatList.stickToEnd) chatList.scrollToEnd()
                    }

                    readonly property int padTop: 18
                    readonly property int padBottom: 18
                    property bool stickToEnd: true
                    property bool _programmaticScroll: false
                    property bool _clampScheduled: false
                    property real _lastContentY: 0
                    property real _lastContentHeight: 0
                    readonly property int count: msgRepeater.count

                    function maxContentY() {
                        return Math.max(0, contentHeight - height)
                    }

                    function scrollToEnd() {
                        var target = maxContentY()
                        _programmaticScroll = true
                        if (moving) cancelFlick()
                        contentY = target
                        _lastContentY = target
                        _programmaticScroll = false
                    }

                    function clampBounds() {
                        var maxY = maxContentY()
                        if (contentY > maxY) {
                            _programmaticScroll = true
                            if (moving) cancelFlick()
                            contentY = maxY
                            _lastContentY = maxY
                            _programmaticScroll = false
                        } else if (contentY < 0) {
                            _programmaticScroll = true
                            if (moving) cancelFlick()
                            contentY = 0
                            _lastContentY = 0
                            _programmaticScroll = false
                        }
                    }

                    // Defer shrink-clamping to Qt.callLater so transient 1-frame height dips
                    // (e.g. ChatMessageContent swapping PlainText -> Markdown/Code Repeater)
                    // never pull contentY upward or snap a scrolled-up reader to 0.
                    function scheduleClampBounds() {
                        if (_clampScheduled) return
                        _clampScheduled = true
                        Qt.callLater(function() {
                            _clampScheduled = false
                            if (!chatList) return
                            if (chatList.stickToEnd && !chatVBar.pressed && !chatList.draggingVertically)
                                chatList.scrollToEnd()
                            else
                                chatList.clampBounds()
                        })
                    }

                    onContentYChanged: {
                        var prevY = _lastContentY
                        _lastContentY = contentY
                        if (_programmaticScroll) return
                        var maxY = maxContentY()
                        if (maxY <= 0) {
                            if (contentY !== 0) {
                                _programmaticScroll = true
                                contentY = 0
                                _lastContentY = 0
                                _programmaticScroll = false
                            }
                            stickToEnd = true
                            return
                        }
                        if (contentY > maxY) {
                            _programmaticScroll = true
                            if (moving) cancelFlick()
                            contentY = maxY
                            _lastContentY = maxY
                            _programmaticScroll = false
                            stickToEnd = true
                            return
                        }
                        if (contentY < prevY && contentY < maxY - 2) {
                            stickToEnd = false
                        } else if (contentY >= maxY - 24) {
                            stickToEnd = true
                        } else {
                            stickToEnd = false
                        }
                    }

                    onContentHeightChanged: {
                        var grew = contentHeight >= _lastContentHeight
                        _lastContentHeight = contentHeight
                        if (grew) {
                            if (stickToEnd && !chatVBar.pressed && !draggingVertically) scrollToEnd()
                        } else {
                            scheduleClampBounds()
                        }
                    }
                    onHeightChanged: {
                        if (stickToEnd && !chatVBar.pressed && !draggingVertically) scrollToEnd()
                        else scheduleClampBounds()
                    }
                    onDraggingVerticallyChanged: {
                        if (!draggingVertically && stickToEnd) scrollToEnd()
                    }

                    Column {
                        id: msgColumn
                        x: 0
                        y: chatList.padTop
                        width: chatList.width
                        spacing: 16

                        Repeater {
                            id: msgRepeater
                            model: visibleChainModel
                            delegate: Item {
                                id: msgWrap
                                required property string msgId
                                readonly property var msg: page.visibleMessagesById[msgId] || ({})
                                readonly property bool isUser: msg.role === "user"
                                readonly property bool isStreamingThis: page.streamingId !== "" && page.streamingId === msgId
                                readonly property bool isActivelyGeneratingThis: page.generating && isStreamingThis
                                readonly property string shownContent: isStreamingThis ? page.streamContent : (msg.content || "")
                                readonly property string shownReasoning: isStreamingThis ? page.streamReasoning : (msg.reasoning || "")
                                readonly property var siblings: page.branchSiblings(msg)
                                readonly property int branchPos: {
                                    for (var i = 0; i < siblings.length; i++) if (siblings[i].id === msgId) return i + 1
                                    return 1
                                }
                                readonly property bool reasoningOpen: page.reasoningExpanded(msgId)

                                width: msgColumn.width
                                implicitHeight: msgInner.implicitHeight
                                height: implicitHeight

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
                                        onTapped: page.toggleReasoning(msgWrap.msgId)
                                    }
                                    Label {
                                        topPadding: 3
                                        bottomPadding: 3
                                        text: (msgWrap.reasoningOpen ? "▾ " : "▸ ")
                                            + (msgWrap.isActivelyGeneratingThis && msgWrap.shownContent === "" ? "Thinking…" : "Reasoning")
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
                                        Layout.preferredHeight: contentHeight + topPadding + bottomPadding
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
                                            page.toggleReasoning(msgWrap.msgId)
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
                                visible: !msgWrap.isUser && msgWrap.isActivelyGeneratingThis && msgWrap.shownContent === "" && !(msgWrap.msg.tool_calls && msgWrap.msg.tool_calls.length > 0)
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
                                streaming: msgWrap.isActivelyGeneratingThis
                            }

                            // Tool Calls executed during this assistant turn (built-in & MCP)
                            Repeater {
                                model: (!msgWrap.isUser && msgWrap.msg.tool_calls && msgWrap.msg.tool_calls.length > 0) ? msgWrap.msg.tool_calls : []
                                delegate: Rectangle {
                                    id: tcCard
                                    required property var modelData
                                    readonly property string callId: modelData.id || ""
                                    readonly property string fnName: (modelData.function && modelData.function.name) ? modelData.function.name : ""
                                    readonly property string fnArgs: (modelData.function && modelData.function.arguments) ? modelData.function.arguments : "{}"
                                    readonly property var callInfo: page.toolResultsByCallId[callId] || null
                                    readonly property string callStatus: callInfo ? (callInfo.status || "done") : (page.generating ? "running" : "done")
                                    readonly property bool awaitingApproval: callStatus === "pending_approval"
                                    readonly property bool expanded: awaitingApproval || page.toolExpanded(callId)
                                    readonly property string callOutput: callInfo ? (callInfo.output || "") : ""
                                    readonly property string callSource: callInfo ? (callInfo.source || "") : (fnName.indexOf("mcp__") === 0 ? "mcp" : "builtin")
                                    readonly property string serverName: callInfo ? (callInfo.server_name || "") : ""

                                    Layout.fillWidth: true
                                    implicitHeight: tcCol.implicitHeight + 16
                                    clip: true
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.surface
                                    border.color: awaitingApproval
                                        ? Qt.alpha(AppTheme.warning, 0.75)
                                        : (callStatus === "error" || callStatus === "denied")
                                            ? Qt.alpha(AppTheme.danger, 0.5)
                                            : AppTheme.border

                                    ColumnLayout {
                                        id: tcCol
                                        anchors.fill: parent
                                        anchors.margins: 8
                                        spacing: 6

                                        // Clickable header row
                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 6
                                            HoverHandler { id: tcHeadHover; cursorShape: Qt.PointingHandCursor }
                                            TapHandler { onTapped: page.toggleTool(tcCard.callId) }

                                            Label {
                                                text: tcCard.expanded ? "▾" : "▸"
                                                color: AppTheme.textFaint
                                                font.pixelSize: AppTheme.fontSmall
                                            }
                                            AppIcon {
                                                name: tcCard.callSource === "mcp" ? "plug" : "tools"
                                                size: 13
                                                color: page.toolStatusTone(tcCard.callStatus)
                                            }
                                            Label {
                                                text: tcCard.fnName
                                                color: AppTheme.text
                                                font.family: "monospace"
                                                font.pixelSize: AppTheme.fontSmall
                                                font.weight: Font.DemiBold
                                                elide: Text.ElideRight
                                                Layout.fillWidth: true
                                            }
                                            Tag {
                                                text: tcCard.callSource === "mcp"
                                                    ? ("MCP" + (tcCard.serverName ? (": " + tcCard.serverName) : ""))
                                                    : "Built-in"
                                                tone: AppTheme.textDim
                                            }
                                            BusyIndicator {
                                                visible: tcCard.callStatus === "running"
                                                running: visible
                                                implicitWidth: 14; implicitHeight: 14
                                            }
                                            Tag {
                                                text: page.toolStatusLabel(tcCard.callStatus)
                                                    + ((tcCard.callInfo && tcCard.callInfo.duration_ms > 0) ? (" · " + tcCard.callInfo.duration_ms + "ms") : "")
                                                tone: page.toolStatusTone(tcCard.callStatus)
                                            }
                                        }

                                        // Expanded Arguments + Approval + Output
                                        ColumnLayout {
                                            visible: tcCard.expanded
                                            Layout.fillWidth: true
                                            spacing: 6

                                            Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: AppTheme.borderSubtle }

                                            Label { text: "Arguments"; color: AppTheme.textFaint; font.pixelSize: 11; font.weight: Font.Medium }
                                            Rectangle {
                                                objectName: "toolArgsBox"
                                                Layout.fillWidth: true
                                                Layout.preferredHeight: Math.min(140, Math.max(28, argsEdit.contentHeight + 12))
                                                Layout.maximumHeight: 140
                                                clip: true
                                                radius: 4
                                                color: AppTheme.bg
                                                border.color: AppTheme.borderSubtle
                                                Flickable {
                                                    id: argsFlick
                                                    objectName: "toolArgsFlick"
                                                    anchors.fill: parent
                                                    anchors.margins: 6
                                                    clip: true
                                                    contentWidth: width
                                                    contentHeight: argsEdit.contentHeight
                                                    interactive: contentHeight > height
                                                    boundsBehavior: Flickable.StopAtBounds
                                                    ScrollBar.vertical: ScrollBar {
                                                        policy: argsFlick.contentHeight > argsFlick.height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff
                                                    }
                                                    TextEdit {
                                                        id: argsEdit
                                                        width: argsFlick.width
                                                        rightPadding: 12
                                                        readOnly: true
                                                        selectByMouse: true
                                                        wrapMode: TextEdit.WrapAnywhere
                                                        color: AppTheme.textDim
                                                        font.family: "monospace"
                                                        font.pixelSize: AppTheme.fontSmall
                                                        text: page.prettyArgs(tcCard.fnArgs)
                                                    }
                                                }
                                            }

                                            // Inline Approval prompt
                                            Rectangle {
                                                visible: tcCard.awaitingApproval
                                                Layout.fillWidth: true
                                                implicitHeight: apprRow.implicitHeight + 14
                                                clip: true
                                                radius: 4
                                                color: Qt.alpha(AppTheme.warning, 0.12)
                                                border.color: Qt.alpha(AppTheme.warning, 0.45)
                                                RowLayout {
                                                    id: apprRow
                                                    anchors.fill: parent
                                                    anchors.margins: 7
                                                    spacing: 6
                                                    Label {
                                                        text: "Allow this tool call?"
                                                        color: AppTheme.warning
                                                        font.pixelSize: AppTheme.fontSmall
                                                        font.weight: Font.DemiBold
                                                        elide: Text.ElideRight
                                                        Layout.fillWidth: true
                                                    }
                                                    AppButton {
                                                        text: "Allow once"
                                                        primary: true
                                                        onClicked: page.approveTool(tcCard.callId, true, false)
                                                    }
                                                    AppButton {
                                                        text: "Allow for chat"
                                                        onClicked: page.approveTool(tcCard.callId, true, true)
                                                    }
                                                    AppButton {
                                                        text: "Deny"
                                                        danger: true
                                                        onClicked: page.approveTool(tcCard.callId, false, false)
                                                    }
                                                }
                                            }

                                            // Tool Output
                                            ColumnLayout {
                                                visible: tcCard.callOutput !== ""
                                                Layout.fillWidth: true
                                                spacing: 4
                                                RowLayout {
                                                    Layout.fillWidth: true
                                                    Label {
                                                        text: (tcCard.callStatus === "error" || tcCard.callStatus === "denied") ? "Error / Output" : "Output"
                                                        color: (tcCard.callStatus === "error" || tcCard.callStatus === "denied") ? AppTheme.danger : AppTheme.textFaint
                                                        font.pixelSize: 11
                                                        font.weight: Font.Medium
                                                        Layout.fillWidth: true
                                                    }
                                                    AppButton {
                                                        text: "Copy"
                                                        flat: true
                                                        onClicked: if (page.store) page.store.copyText(tcCard.callOutput, "Copied tool output")
                                                    }
                                                }
                                                Rectangle {
                                                    objectName: "toolOutputBox"
                                                    Layout.fillWidth: true
                                                    Layout.preferredHeight: Math.min(220, Math.max(28, outEdit.contentHeight + 12))
                                                    Layout.maximumHeight: 220
                                                    clip: true
                                                    radius: 4
                                                    color: AppTheme.bg
                                                    border.color: (tcCard.callStatus === "error" || tcCard.callStatus === "denied")
                                                        ? Qt.alpha(AppTheme.danger, 0.4) : AppTheme.borderSubtle
                                                    Flickable {
                                                        id: outFlick
                                                        objectName: "toolOutputFlick"
                                                        anchors.fill: parent
                                                        anchors.margins: 6
                                                        clip: true
                                                        contentWidth: width
                                                        contentHeight: outEdit.contentHeight
                                                        interactive: contentHeight > height
                                                        boundsBehavior: Flickable.StopAtBounds
                                                        ScrollBar.vertical: ScrollBar {
                                                            policy: outFlick.contentHeight > outFlick.height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff
                                                        }
                                                        TextEdit {
                                                            id: outEdit
                                                            width: outFlick.width
                                                            rightPadding: 12
                                                            readOnly: true
                                                            selectByMouse: true
                                                            wrapMode: TextEdit.WrapAnywhere
                                                            color: AppTheme.textDim
                                                            font.family: "monospace"
                                                            font.pixelSize: AppTheme.fontSmall
                                                            text: tcCard.callOutput
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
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
                                        AppButton { text: "‹"; flat: true; onClicked: page.switchBranch(msgWrap.msg, -1) }
                                        Label {
                                            text: msgWrap.branchPos + " / " + msgWrap.siblings.length
                                            color: AppTheme.textDim
                                            font.family: "monospace"
                                            font.pixelSize: AppTheme.fontSmall
                                        }
                                        AppButton { text: "›"; flat: true; onClicked: page.switchBranch(msgWrap.msg, 1) }
                                    }
                                }

                                AppButton {
                                    visible: msgWrap.shownContent !== ""
                                    text: "Copy"; flat: true
                                    onClicked: if (page.store) page.store.copyText(msgWrap.shownContent, "Copied message")
                                }
                                AppButton {
                                    visible: msgWrap.isUser && !page.generating
                                    text: "Edit"; flat: true
                                    onClicked: { editMsgDialog.targetMsg = msgWrap.msg; editMsgArea.text = msgWrap.msg.content || ""; editMsgDialog.open() }
                                }
                                AppButton {
                                    visible: !msgWrap.isUser && !page.generating
                                    text: "Regenerate"; flat: true
                                    onClicked: page.regenerate(msgWrap.msg)
                                }
                                Item { visible: !msgWrap.isUser; Layout.fillWidth: true }
                            }
                        }
                    }
                                }
                            }
                        }
                    }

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
            }

            // Sticky Pending Tool Approval bar (visible above composer if awaiting decision;
            // height-capped with scrollable arguments so large payloads never crowd out the chat)
            Rectangle {
                id: stickyApprovalBar
                objectName: "stickyApprovalBar"
                visible: page.pendingApprovalList.length > 0
                Layout.fillWidth: true
                readonly property var firstReq: page.pendingApprovalList.length > 0 ? page.pendingApprovalList[0] : null
                readonly property bool hasArgs: !!(firstReq && firstReq.arguments)
                readonly property int maxBarHeight: Math.min(200, Math.max(96, Math.floor(centerStage.height * 0.35)))
                readonly property int maxArgsHeight: Math.max(28, maxBarHeight - stickyApprHeader.implicitHeight - 22)
                readonly property int desiredArgsHeight: hasArgs ? Math.min(maxArgsHeight, Math.max(24, stickyArgsEdit.contentHeight + 10)) : 0
                Layout.preferredHeight: Math.min(maxBarHeight, stickyApprHeader.implicitHeight + (hasArgs ? desiredArgsHeight + 6 : 0) + 16)
                Layout.maximumHeight: maxBarHeight
                clip: true
                color: Qt.alpha(AppTheme.warning, 0.14)
                Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Qt.alpha(AppTheme.warning, 0.45) }
                ColumnLayout {
                    id: stickyApprCol
                    width: Math.min(780, parent.width - 36)
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.topMargin: 8
                    anchors.bottomMargin: 8
                    spacing: 6
                    RowLayout {
                        id: stickyApprHeader
                        Layout.fillWidth: true
                        spacing: 8
                        AppIcon { name: "warning"; size: 15; color: AppTheme.warning }
                        Label {
                            text: stickyApprovalBar.firstReq
                                ? ("Approval required for " + stickyApprovalBar.firstReq.name
                                   + (stickyApprovalBar.firstReq.server_name ? (" (" + stickyApprovalBar.firstReq.server_name + ")") : "")
                                   + (page.pendingApprovalList.length > 1 ? (" (+" + (page.pendingApprovalList.length - 1) + " more)") : ""))
                                : ""
                            color: AppTheme.text
                            font.pixelSize: AppTheme.fontSmall
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        AppButton {
                            objectName: "stickyApprovalAllowOnce"
                            text: "Allow once"
                            primary: true
                            onClicked: if (stickyApprovalBar.firstReq) page.approveTool(stickyApprovalBar.firstReq.call_id, true, false)
                        }
                        AppButton {
                            objectName: "stickyApprovalAllowChat"
                            text: "Allow for chat"
                            onClicked: if (stickyApprovalBar.firstReq) page.approveTool(stickyApprovalBar.firstReq.call_id, true, true)
                        }
                        AppButton {
                            objectName: "stickyApprovalDeny"
                            text: "Deny"
                            danger: true
                            onClicked: if (stickyApprovalBar.firstReq) page.approveTool(stickyApprovalBar.firstReq.call_id, false, false)
                        }
                    }
                    Rectangle {
                        objectName: "stickyApprovalArgsBox"
                        visible: stickyApprovalBar.hasArgs
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        radius: 4
                        color: Qt.alpha(AppTheme.bg, 0.55)
                        border.color: Qt.alpha(AppTheme.warning, 0.3)
                        Flickable {
                            id: stickyArgsFlick
                            objectName: "stickyApprovalArgsFlick"
                            anchors.fill: parent
                            anchors.margins: 5
                            clip: true
                            contentWidth: width
                            contentHeight: stickyArgsEdit.contentHeight
                            interactive: contentHeight > height
                            boundsBehavior: Flickable.StopAtBounds
                            ScrollBar.vertical: ScrollBar {
                                policy: stickyArgsFlick.contentHeight > stickyArgsFlick.height ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff
                            }
                            TextEdit {
                                id: stickyArgsEdit
                                objectName: "stickyApprovalArgsText"
                                width: stickyArgsFlick.width
                                rightPadding: 12
                                readOnly: true
                                selectByMouse: true
                                wrapMode: TextEdit.WrapAnywhere
                                color: AppTheme.textDim
                                font.family: "monospace"
                                font.pixelSize: 11
                                text: stickyApprovalBar.firstReq ? page.prettyArgs(stickyApprovalBar.firstReq.arguments) : ""
                                onTextChanged: stickyArgsFlick.contentY = 0
                            }
                        }
                    }
                }
            }

            // Clean Composer Bar with inline power pills
            Item {
                objectName: "chatComposerBar"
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

                            // Inline Tools & MCP toggle pill
                            FilterChip {
                                text: (page.store && page.store.toolsEnabled)
                                    ? ("Tools: " + (page.convToolsOn ? (page.store.activeToolCount + " active") : "Paused"))
                                    : "Tools: Off"
                                active: !!(page.store && page.store.toolsEnabled && page.convToolsOn && page.store.activeToolCount > 0)
                                onClicked: {
                                    if (!page.store || !page.store.toolsEnabled) {
                                        page.openToolsSettings()
                                    } else {
                                        page.updateParam("tools_enabled", !page.convToolsOn)
                                    }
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
                                { "id": "tools",     "label": "Tools" },
                                { "id": "loop",      "label": page.activeLoop ? "Loop" : "Model" },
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

                        // TAB: TOOLS & MCP
                        ColumnLayout {
                            visible: page.inspectorTab === "tools"
                            Layout.fillWidth: true
                            spacing: 10

                            Card {
                                Layout.fillWidth: true
                                implicitHeight: tSumCol.implicitHeight + 20
                                ColumnLayout {
                                    id: tSumCol
                                    anchors.fill: parent
                                    anchors.margins: 10
                                    spacing: 6
                                    RowLayout {
                                        Layout.fillWidth: true
                                        AppIcon { name: "tools"; size: 14; color: AppTheme.accent }
                                        Label { text: "Tools & MCP"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                        Tag {
                                            text: (page.store && page.store.toolsEnabled) ? "Enabled" : "Off"
                                            tone: (page.store && page.store.toolsEnabled) ? AppTheme.success : AppTheme.textFaint
                                        }
                                    }
                                    Label {
                                        Layout.fillWidth: true
                                        text: (page.store && page.store.toolsEnabled)
                                            ? (page.store.activeToolCount + " active tool(s) · " + page.store.connectedMcpCount + " MCP server(s) connected")
                                            : "Enable built-in system tools or connect MCP servers in Settings."
                                        color: AppTheme.textDim
                                        font.pixelSize: AppTheme.fontSmall
                                        wrapMode: Text.WordWrap
                                    }
                                    RowLayout {
                                        visible: !!(page.store && page.store.toolsEnabled)
                                        Layout.fillWidth: true
                                        Label { text: "Use tools in this chat"; color: AppTheme.text; font.pixelSize: AppTheme.fontSmall; Layout.fillWidth: true }
                                        AppSwitch {
                                            checked: page.convToolsOn
                                            onToggled: page.updateParam("tools_enabled", checked)
                                        }
                                    }
                                    AppButton {
                                        Layout.fillWidth: true
                                        text: "Configure Tools & MCP…"
                                        primary: !(page.store && page.store.toolsEnabled)
                                        onClicked: page.openToolsSettings()
                                    }
                                }
                            }

                            Label {
                                visible: !!(page.store && page.store.toolsEnabled)
                                text: "Active Tools (" + (page.store ? page.store.activeToolCount : 0) + ")"
                                color: AppTheme.textFaint
                                font.pixelSize: AppTheme.fontSmall
                                font.weight: Font.Medium
                            }

                            Label {
                                visible: !!(page.store && page.store.toolsEnabled && page.store.activeToolCount === 0)
                                Layout.fillWidth: true
                                text: "No built-in groups enabled and no MCP servers connected yet."
                                color: AppTheme.textFaint
                                font.italic: true
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }

                            Repeater {
                                model: (page.store && page.store.activeTools) ? page.store.activeTools : []
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    implicitHeight: tiCol.implicitHeight + 12
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.surface
                                    border.color: AppTheme.borderSubtle
                                    ColumnLayout {
                                        id: tiCol
                                        anchors.fill: parent
                                        anchors.margins: 6
                                        spacing: 3
                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 4
                                            Label {
                                                text: modelData.name || ""
                                                color: AppTheme.text
                                                font.family: "monospace"
                                                font.pixelSize: 11
                                                font.weight: Font.DemiBold
                                                elide: Text.ElideRight
                                                Layout.fillWidth: true
                                            }
                                            Tag {
                                                text: modelData.source === "mcp" ? (modelData.server_name || "MCP") : "Built-in"
                                                tone: modelData.source === "mcp" ? AppTheme.info : AppTheme.accent
                                            }
                                        }
                                        Label {
                                            Layout.fillWidth: true
                                            text: modelData.description || ""
                                            color: AppTheme.textDim
                                            font.pixelSize: 11
                                            wrapMode: Text.WordWrap
                                            maximumLineCount: 3
                                            elide: Text.ElideRight
                                        }
                                    }
                                }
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

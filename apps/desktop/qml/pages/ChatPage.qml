import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"

Item {
    id: page
    property var api
    property var events
    property bool experimentalAudio: false

    property var conversations: []
    property var currentConv: null
    property var messages: []          // tree nodes
    property var chain: []             // active branch (root→leaf)
    property var library: []
    property var instances: []
    property bool generating: false
    property bool loadingModel: false
    property string waitingForModelId: ""
    property var pendingGeneration: null
    property string streamingId: ""
    // Live text of the in-flight message; the bubble binds these directly.
    property string streamContent: ""
    property string streamReasoning: ""
    property var lastStats: null
    property string errorText: ""
    property var expandedReasoning: ({})   // messageId → bool
    property bool _pinningChat: false
    property int _chatSwitchGen: 0
    property int _reloadSeq: 0
    property var _pendingChatLoad: null
    ListModel { id: chainModel }
    property var chainMessagesById: ({})
    onChainChanged: page.syncChainModel()

    function syncChainModel() {
        var list = page.chain || []
        var byId = {}
        for (var i = 0; i < list.length; i++) {
            if (list[i] && list[i].id)
                byId[list[i].id] = list[i]
        }
        page.chainMessagesById = byId

        var idx = 0
        while (idx < list.length) {
            var wantId = list[idx] ? String(list[idx].id || "") : ""
            if (idx < chainModel.count) {
                var curId = chainModel.get(idx).msgId
                if (curId === wantId) {
                    idx++
                    continue
                }
                var foundAt = -1
                for (var k = idx + 1; k < chainModel.count; k++) {
                    if (chainModel.get(k).msgId === wantId) { foundAt = k; break }
                }
                if (foundAt >= 0) {
                    chainModel.remove(idx, foundAt - idx)
                    idx++
                    continue
                }
                var appearsLater = false
                for (var m = idx + 1; m < list.length; m++) {
                    if (list[m] && String(list[m].id || "") === curId) { appearsLater = true; break }
                }
                if (appearsLater) {
                    chainModel.insert(idx, { "msgId": wantId })
                    idx++
                    continue
                }
                chainModel.setProperty(idx, "msgId", wantId)
                idx++
            } else {
                chainModel.append({ "msgId": wantId })
                idx++
            }
        }
        if (chainModel.count > list.length) {
            chainModel.remove(list.length, chainModel.count - list.length)
        }
    }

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
    property string pendingAudioPath: ""
    property string pendingAudioName: ""
    property bool conversationsLoading: false
    property bool messagesLoading: false
    property bool showArchived: false
    property int selectedModelIndex: -1
    signal openLibrary()
    signal configureModel(string modelId)

    // Combo in the window header binds this so it refreshes with the library.
    readonly property var headerModels: {
        var _ = page.library
        var __ = page.experimentalAudio
        return page.chatModels()
    }

    function modelLoadState(modelId) {
        if (!modelId) return ""
        var list = page.instances || []
        for (var i = 0; i < list.length; i++) {
            if (list[i].model_id === modelId)
                return list[i].state || ""
        }
        return ""
    }
    function modelIsLive(modelId) {
        var st = page.modelLoadState(modelId)
        return st === "ready" || st === "busy"
    }
    function modelIsActive(modelId) {
        var st = page.modelLoadState(modelId)
        return st === "ready" || st === "busy" || st === "loading" || st === "starting"
    }
    // Map of live model ids for the header combo highlight. New object when
    // instances change so the combo restyles without replacing its model.
    readonly property var readyModelIds: {
        var list = page.instances || []
        var m = ({})
        for (var i = 0; i < list.length; i++) {
            var st = list[i].state
            if (st === "ready" || st === "busy")
                m[list[i].model_id] = true
        }
        return m
    }

    function modelState() {
        if (!page.currentConv) return "Choose a model"
        var st = page.modelLoadState(page.currentConv.model_id)
        if (!st) return "Not loaded"
        if (st === "ready" || st === "busy") return "Ready"
        return st
    }

    Shortcut { sequence: "Ctrl+N"; onActivated: page.newConversation() }
    Shortcut { sequence: "Ctrl+,"; onActivated: page.openChatSettings() }
    Shortcut {
        sequence: "Escape"
        enabled: page.generating
        onActivated: {
            if (page.currentConv) page.api.post("/api/v1/chat/" + page.currentConv.id + "/stop", {}, function() {})
        }
    }

    function isSpeculativeDraft(m) {
        if (!m) return false
        var meta = m.metadata || {}
        if (meta.speculative_draft) return true
        var arch = String(m.architecture || "").toLowerCase()
        if (arch === "gemma4-assistant" || arch === "gemma4_assistant"
                || arch === "eagle3" || arch === "dflash" || arch === "dflash-draft"
                || arch === "dspark"
                || arch === "muse-glimmer-assistant" || arch === "muse_glimmer_assistant"
                || arch === "museglimmer-assistant")
            return true
        // Path fallback if library metadata hasn't been rescanned yet.
        var path = String(m.primary_path || m.alias || "").toLowerCase()
        var base = path.split("/").pop() || path
        if (base.indexOf("mtp-") === 0
            || base.indexOf("eagle3-") === 0
            || base.indexOf("dflash-") === 0
            || base.indexOf("dspark-") === 0)
            return true
        if (base.indexOf("assistant") >= 0 && (base.indexOf("glimmer") >= 0 || base.indexOf("gemma-4") >= 0 || base.indexOf("gemma4") >= 0))
            return true
        return false
    }

    function isEmbeddingModel(m) {
        if (!m) return false
        var meta = m.metadata || {}
        return !!(meta.is_embedding || meta.is_reranker)
    }

    function isDiffusionModel(m) {
        if (!m) return false
        var meta = m.metadata || {}
        if (m.modality === "diffusion" || meta.modality === "diffusion") return true
        if (meta.diffusion_kind || meta.sd_family) return true
        // Block-diffusion LMs (DiffusionGemma) are chat models.
        if (meta.is_diffusion) return false
        var path = String(m.primary_path || m.alias || "").toLowerCase()
        var fams = ["qwen-image", "qwen_image", "flux", "sdxl", "sd-xl",
                    "stable-diffusion", "stable_diffusion", "chroma", "z-image",
                    "wan2", "wan-2", "wanx", "ltx", "hunyuanvideo", "hunyuan-video"]
        for (var i = 0; i < fams.length; i++) {
            if (path.indexOf(fams[i]) >= 0) return true
        }
        return false
    }

    // Chat targets only — MTP/EAGLE/DFlash/DSpark sidecars, embedders, and
    // diffusion checkpoints belong elsewhere, not as conversation models.
    function chatModels() {
        return (page.library || []).filter(function(m) {
            return !page.isSpeculativeDraft(m) && !page.isEmbeddingModel(m) && !page.isDiffusionModel(m)
        })
    }

    function currentModel() {
        if (!page.currentConv) return null
        for (var i = 0; i < page.library.length; i++) {
            if (page.library[i].id === page.currentConv.model_id) return page.library[i]
        }
        return null
    }
    function modelSupportsAudio() {
        var m = page.currentModel()
        if (!m || !m.metadata) return false
        if (m.metadata.speculative_draft) return false
        return !!m.metadata.has_audio
    }
    function canAttachAudio() {
        return page.experimentalAudio && page.modelSupportsAudio()
    }

    function isMuseGlimmerChatModel(m) {
        if (!m) return false
        var arch = String(m.architecture || "").toLowerCase()
        if (!arch || arch.indexOf("assistant") >= 0) return false
        return arch.indexOf("muse-glimmer") >= 0
            || arch.indexOf("muse_glimmer") >= 0
            || arch.indexOf("museglimmer") >= 0
    }
    function reasoningControl() {
        var m = page.currentModel()
        if (!m) return null
        var r = m.metadata && m.metadata.reasoning ? m.metadata.reasoning : null
        if (r && r.style && r.efforts && r.efforts.length > 0)
            return r
        if (page.isMuseGlimmerChatModel(m)) {
            return {
                "style": "reasoning_strength",
                "efforts": ["low", "medium", "high", "xhigh"],
                "default_effort": "low",
                "can_disable": false
            }
        }
        return null
    }
    function reasoningLabel(value) {
        switch (String(value || "").toLowerCase()) {
        case "off": case "none": return "Off"
        case "on": return "On"
        case "minimal": return "Minimal"
        case "low": return "Low"
        case "medium": return "Medium"
        case "high": return "High"
        case "xhigh": return "Extra high"
        case "max": return "Max"
        default: return value ? String(value) : ""
        }
    }
    function reasoningCanDisable() {
        var r = page.reasoningControl()
        return !!(r && r.can_disable)
    }
    function reasoningOptions() {
        var r = page.reasoningControl()
        if (!r) return []
        var out = []
        for (var i = 0; i < r.efforts.length; i++) {
            out.push({ "value": r.efforts[i], "label": page.reasoningLabel(r.efforts[i]) })
        }
        return out
    }
    function reasoningIndex() {
        var opts = page.reasoningOptions()
        var cur = (paramsDrawer.params && paramsDrawer.params.reasoning_effort) || ""
        for (var i = 0; i < opts.length; i++) {
            if (opts[i].value === cur) return i
        }
        return 0
    }
    function syncReasoningEffort() {
        var r = page.reasoningControl()
        if (!r) return
        var cur = paramsDrawer.params ? paramsDrawer.params.reasoning_effort : ""
        var ok = false
        for (var i = 0; i < r.efforts.length; i++) {
            if (r.efforts[i] === cur) { ok = true; break }
        }
        if (!ok)
            paramsDrawer.updateParam("reasoning_effort", r.default_effort || r.efforts[0])
    }

    function reasoningExpanded(id) { return !!page.expandedReasoning[id] }
    function setReasoningExpanded(id, on) {
        var m = {}
        for (var k in page.expandedReasoning) m[k] = page.expandedReasoning[k]
        m[id] = !!on
        page.expandedReasoning = m
    }
    function toggleReasoning(id) {
        page.setReasoningExpanded(id, !page.reasoningExpanded(id))
    }
    function reasoningPreview(text) {
        if (!text) return ""
        var one = text.replace(/\s+/g, " ").trim()
        return one.length > 90 ? one.substring(0, 90) + "…" : one
    }

    function reload() {
        page.conversationsLoading = true
        api.get("/api/v1/chat" + (page.showArchived ? "?archived=1" : ""), function(st, data) {
            page.conversationsLoading = false
            if (st === 200) page.conversations = (data && data.conversations) || []
        })
        api.get("/api/v1/models", function(st, data) {
            if (st === 200) page.library = (data && data.models) || []
        })
        api.get("/api/v1/instances", function(st, data) {
            if (st === 200) page.instances = (data && data.instances) || []
        })
    }

    function applyChatLoad(st, data) {
        page.messagesLoading = false
        if (st !== 200) {
            page.messages = []
            page.chain = []
            return
        }
        page.messages = (data && data.messages) || []
        page.chain = page.buildChain(page.latestLeaf())
        chatList.stickToEnd = true
        page.pinChatToEnd()
    }

    function finishChatSwitch() {
        var pending = page._pendingChatLoad
        if (!pending || !pending.ready || pending.gen !== page._chatSwitchGen)
            return
        if (chatFadeOut.running)
            return
        page._pendingChatLoad = null
        page.applyChatLoad(pending.st, pending.data)
        chatFadeIn.start()
    }

    function openConversation(c) {
        var same = page.currentConv && c && page.currentConv.id === c.id
        var gen = ++page._chatSwitchGen
        page.currentConv = c
        page.errorText = ""
        page.messagesLoading = true
        page.lastStats = same ? page.lastStats : null
        paramsDrawer.loadForConversation(c)
        page.syncModelSelector()
        if (same) {
            api.get("/api/v1/chat/" + c.id + "/messages", function(st, data) {
                if (gen !== page._chatSwitchGen) return
                page.applyChatLoad(st, data)
            })
            return
        }
        if (!same) {
            page._reloadSeq++
            chainModel.clear()
            page.chainMessagesById = ({})
        }
        page._pendingChatLoad = { "gen": gen, "st": 0, "data": null, "ready": false }
        chatFadeIn.stop()
        if (!chatFadeOut.running)
            chatFadeOut.start()
        api.get("/api/v1/chat/" + c.id + "/messages", function(st, data) {
            if (gen !== page._chatSwitchGen) return
            page._pendingChatLoad = { "gen": gen, "st": st, "data": data, "ready": true }
            page.finishChatSwitch()
        })
    }

    // Keep the selector aligned with the conversation's actual model,
    // including after the library reloads (which resets the combo).
    function currentModelId() {
        var models = page.chatModels()
        return page.selectedModelIndex >= 0 && models.length > page.selectedModelIndex
            ? models[page.selectedModelIndex].id : ""
    }

    function setConversationModel(i) {
        var models = page.chatModels()
        if (!models.length || i < 0 || i >= models.length)
            return
        page.selectedModelIndex = i
        var mid = models[i].id
        if (page.currentConv && page.currentConv.model_id !== mid) {
            page.api.patch("/api/v1/chat/" + page.currentConv.id,
                { "model_id": mid }, function(st) {
                    if (st === 200) {
                        page.currentConv.model_id = mid
                        page.currentConvChanged()
                        page.syncReasoningEffort()
                    }
                })
        }
        // Already in memory (or currently loading): just switch. The load
        // dialog is only for models that still need to be started.
        if (!page.modelIsActive(mid))
            page.configureModel(mid)
    }

    function openChatSettings() {
        if (page.currentConv)
            paramsDrawer.loadForConversation(page.currentConv)
        paramsDrawer.open()
    }
    function openParams() { page.openChatSettings() }
    function openSystemPrompt() { page.openChatSettings() }

    function syncModelSelector() {
        var models = page.chatModels()
        if (models.length === 0) return
        var want = page.currentConv ? page.currentConv.model_id : page.currentModelId()
        if (want) {
            for (var i = 0; i < models.length; i++) {
                if (models[i].id === want) {
                    if (page.selectedModelIndex !== i) page.selectedModelIndex = i
                    return
                }
            }
        }
        if (page.selectedModelIndex < 0)
            page.selectedModelIndex = 0
    }
    onLibraryChanged: {
        syncModelSelector()
        page.syncReasoningEffort()
    }
    onHeaderModelsChanged: page.syncModelSelector()

    function latestLeaf() {
        var hasChild = {}
        for (var i = 0; i < page.messages.length; i++)
            if (page.messages[i].parent_id) hasChild[page.messages[i].parent_id] = true
        var leaf = ""
        for (var j = page.messages.length - 1; j >= 0; j--)
            if (!hasChild[page.messages[j].id]) { leaf = page.messages[j].id; break }
        return leaf
    }

    function buildChain(leafId) {
        var byId = {}
        for (var i = 0; i < page.messages.length; i++) byId[page.messages[i].id] = page.messages[i]
        var chain = []
        var cur = leafId
        var guard = 0
        while (cur && byId[cur] && guard++ < 10000) {
            chain.unshift(byId[cur])
            cur = byId[cur].parent_id
        }
        return chain
    }

    function siblingsOf(msg) {
        var out = []
        for (var i = 0; i < page.messages.length; i++)
            if (page.messages[i].parent_id === msg.parent_id && page.messages[i].id !== msg.id)
                out.push(page.messages[i])
        return out
    }

    function newConversation() {
        var mid = page.currentModelId()
        if (!mid) {
            page.errorText = "Choose a local model before creating a chat. Browse models to download or import one."
            return
        }
        api.post("/api/v1/chat", { "model_id": mid, "title": "New chat" },
            function(st, data) {
                if (st === 201) {
                    page.reload()
                    page.openConversation(data)
                }
            })
    }

    function startGeneration(body) {
        if (!page.currentConv) return
        api.post("/api/v1/chat/" + page.currentConv.id + "/generate", body,
            function(st, data) {
                if (st !== 202) {
                    page.generating = false
                    page.errorText = (data && (data.detail || data.error)) || ("HTTP " + st)
                } else {
                    page.beginStreamingMessage(data.message_id)
                }
            })
    }

    function tryStartPendingGeneration() {
        if (!page.pendingGeneration || !page.waitingForModelId) return
        var ready = page.instances.some(function(i) {
            return i.model_id === page.waitingForModelId && (i.state === "ready" || i.state === "busy")
        })
        var failed = page.instances.some(function(i) {
            return i.model_id === page.waitingForModelId && ["failed", "crashed"].indexOf(i.state) >= 0
        })
        if (ready) {
            var request = page.pendingGeneration
            page.pendingGeneration = null
            page.waitingForModelId = ""
            page.loadingModel = false
            modelWaitTimer.stop()
            page.startGeneration(request)
        } else if (failed) {
            page.pendingGeneration = null
            page.waitingForModelId = ""
            page.loadingModel = false
            page.generating = false
            modelWaitTimer.stop()
            page.errorText = "This model could not load. Open the Library to review diagnostics or configure a safer load."
        }
    }

    function startWhenModelReady(body) {
        if (!page.currentConv) return
        // A generation starts only after the selected model is ready. The old
        // parallel load/generate requests raced on slower hardware.
        var mid = page.currentConv.model_id
        if (!mid) {
            page.generating = false
            page.errorText = "Choose a model for this chat before generating."
            return
        }
        var loaded = page.instances.some(function(i) {
            return i.model_id === mid && (i.state === "ready" || i.state === "busy")
        })
        if (!loaded && mid) {
            page.loadingModel = true
            page.waitingForModelId = mid
            page.pendingGeneration = body
            modelWaitTimer.restart()
            api.post("/api/v1/models/" + mid + "/load", {}, function(st, data) {
                if (st !== 202) {
                    page.generating = false
                    page.loadingModel = false
                    page.pendingGeneration = null
                    page.waitingForModelId = ""
                    modelWaitTimer.stop()
                    page.errorText = "Auto-load failed: " + ((data && (data.detail || data.error)) || st)
                }
            })
            return
        }
        page.startGeneration(body)
    }

    function send() {
        var text = input.text.trim()
        var hasAudio = page.pendingAudioPath !== ""
        if ((!text && !hasAudio) || !page.currentConv || page.generating) return
        if (hasAudio && !page.canAttachAudio()) {
            page.errorText = "Audio attachments require experimental audio models and an audio-capable model."
            return
        }
        input.text = ""
        page.errorText = ""
        page._reloadSeq++
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        chatList.stickToEnd = true
        page.pinChatToEnd()
        var body = { "content": text, "params": paramsDrawer.params }
        if (hasAudio) {
            body.audio = {
                "path": page.pendingAudioPath,
                "name": page.pendingAudioName
            }
            page.pendingAudioPath = ""
            page.pendingAudioName = ""
        }
        page.startWhenModelReady(body)
    }

    // Append the assistant message to the visible chain immediately so
    // tokens stream into it in place — no separate floating bubble.
    // Do not wipe streamContent: chat.token can arrive before HTTP 202.
    function beginStreamingMessage(messageId) {
        page.streamingId = messageId
        var exists = false
        for (var i = 0; i < page.messages.length; i++) {
            if (page.messages[i].id === messageId) { exists = true; break }
        }
        if (exists) {
            if (chatList.stickToEnd) page.pinChatToEnd()
            return
        }
        var msg = {
            "id": messageId, "conv_id": page.currentConv.id,
            "parent_id": page.chain.length ? page.chain[page.chain.length - 1].id : "",
            "role": "assistant", "content": "", "reasoning": "",
            "created_at": new Date().toISOString()
        }
        var msgs = page.messages.slice()
        msgs.push(msg)
        page.messages = msgs
        var ch = page.chain.slice()
        ch.push(msg)
        page.chain = ch
        if (chatList.stickToEnd) page.pinChatToEnd()
    }

    function regenerate(assistantMsg) {
        if (!page.currentConv || page.generating) return
        page._reloadSeq++
        page.generating = true
        page.streamingId = ""
        page.streamContent = ""
        page.streamReasoning = ""
        chatList.stickToEnd = true
        page.pinChatToEnd()
        page.startWhenModelReady(
            { "parent_id": assistantMsg.parent_id, "content": "", "params": paramsDrawer.params })
    }

    Connections {
        target: page.events
        function onEventReceived(name, payload) {
            if (name === "chat.token" && page.currentConv && payload.conv_id === page.currentConv.id) {
                if (payload.error) {
                    page.errorText = payload.error
                    page._reloadSeq++
                    page.generating = false
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                    page.reloadMessagesSoon()
                    return
                }
                if (payload.message_id && !page.streamingId && page.generating)
                    page.beginStreamingMessage(payload.message_id)
                if (payload.replace || payload.snapshot !== undefined || payload.reasoning_snapshot !== undefined) {
                    if (payload.snapshot !== undefined)
                        page.streamContent = payload.snapshot
                    if (payload.reasoning_snapshot !== undefined)
                        page.streamReasoning = payload.reasoning_snapshot
                    if (chatList.stickToEnd && followTimer.running === false) followTimer.start()
                } else if (payload.delta || payload.reasoning_delta) {
                    if (payload.delta) page.streamContent += payload.delta
                    if (payload.reasoning_delta) page.streamReasoning += payload.reasoning_delta
                    if (chatList.stickToEnd && followTimer.running === false) followTimer.start()
                }
                if ((payload.reasoning_delta || payload.reasoning_snapshot) && page.streamingId)
                    page.setReasoningExpanded(page.streamingId, true)
                if (payload.done) {
                    var doneId = page.streamingId || payload.message_id || ""
                    page._reloadSeq++
                    page.commitStreamedMessage(doneId, page.streamContent, page.streamReasoning, payload.stats || null)
                    page.generating = false
                    page.streamingId = ""
                    page.streamContent = ""
                    page.streamReasoning = ""
                    page.lastStats = payload.stats || null
                    if (chatList.stickToEnd) page.pinChatToEnd()
                    page.reloadMessagesSoon()
                }
            }
            if (name === "chat.message" && page.currentConv && payload.conv_id === page.currentConv.id) {
                page.reloadMessagesSoon()
            }
            if (name === "instance.state_changed") {
                // Refresh live instances only. Reloading the whole library
                // replaces the header combo model and Qt snaps it to index 0.
                page.api.get("/api/v1/instances", function(st, data) {
                    if (st === 200)
                        page.instances = (data && data.instances) || []
                    if (page.loadingModel)
                        page.tryStartPendingGeneration()
                })
            }
            if (name === "library.model_updated" || name === "library.scanned") {
                page.reload()
            }
        }
    }

    Timer {
        id: reloadTimer
        interval: 150
        onTriggered: {
            if (!page.currentConv) return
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
                if (chatList.stickToEnd) page.pinChatToEnd()
            })
        }
    }
    function reloadMessagesSoon() { reloadTimer.restart() }

    Timer {
        id: modelWaitTimer
        interval: 650
        repeat: true
        onTriggered: {
            page.api.get("/api/v1/instances", function(st, data) {
                if (st === 200) {
                    page.instances = (data && data.instances) || []
                    page.tryStartPendingGeneration()
                }
            })
        }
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

    Timer {
        id: followTimer
        interval: 120
        onTriggered: page.pinChatToEnd()
    }

    ParallelAnimation {
        id: chatFadeOut
        onStopped: page.finishChatSwitch()
        NumberAnimation {
            target: chatPane
            property: "opacity"
            to: 0
            duration: AppTheme.motion
            easing.type: Easing.OutCubic
        }
        NumberAnimation {
            target: chatPaneShift
            property: "y"
            to: 8
            duration: AppTheme.motion
            easing.type: Easing.OutCubic
        }
    }
    ParallelAnimation {
        id: chatFadeIn
        NumberAnimation {
            target: chatPane
            property: "opacity"
            to: 1
            duration: AppTheme.motion
            easing.type: Easing.OutCubic
        }
        NumberAnimation {
            target: chatPaneShift
            property: "y"
            to: 0
            duration: AppTheme.motion
            easing.type: Easing.OutCubic
        }
    }

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // Conversation list
        Rectangle {
            Layout.fillHeight: true
            width: 240
            color: AppTheme.bgAlt
            border.color: AppTheme.border
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 8
                RowLayout {
                    Layout.fillWidth: true
                    AppButton { text: "+ New chat"; primary: true; Layout.fillWidth: true; onClicked: page.newConversation() }
                }
                SearchField {
                    id: convSearch
                    Layout.fillWidth: true
                    placeholderText: "Search chats…"
                    searchLabel: "Search chats"
                }
                AppButton {
                    Layout.fillWidth: true
                    text: page.showArchived ? "Show active chats" : "View archived chats"
                    onClicked: {
                        page.showArchived = !page.showArchived
                        page.currentConv = null
                        page.chain = []
                        page.reload()
                    }
                }
                ListView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    model: page.conversations.filter(function(c) {
                        return convSearch.text === "" ||
                            c.title.toLowerCase().indexOf(convSearch.text.toLowerCase()) >= 0
                    })
                    add: Transition {
                        NumberAnimation { property: "opacity"; from: 0; to: 1; duration: AppTheme.motion; easing.type: Easing.OutCubic }
                    }
                    displaced: Transition {
                        NumberAnimation { property: "y"; duration: AppTheme.motion; easing.type: Easing.OutCubic }
                    }
                    delegate: ItemDelegate {
                        width: ListView.view.width
                        height: 40
                        highlighted: page.currentConv && page.currentConv.id === modelData.id
                        text: modelData.title
                        onClicked: page.openConversation(modelData)
                        contentItem: Row {
                            spacing: 6
                            Text {
                                text: modelData.title
                                color: AppTheme.text
                                elide: Text.ElideRight
                                width: parent.width - 40
                                anchors.verticalCenter: parent.verticalCenter
                            }
                        }
                        Menu {
                            id: convMenu
                            MenuItem {
                                text: "Rename"
                                onTriggered: {
                                    renameDialog.targetConv = modelData
                                    renameDialog.open()
                                }
                            }
                            MenuItem {
                                text: modelData.archived ? "Unarchive" : "Archive"
                                onTriggered: page.api.patch("/api/v1/chat/" + modelData.id,
                                    { "archived": !modelData.archived }, function() { page.reload() })
                            }
                            MenuItem {
                                text: "Delete"
                                onTriggered: {
                                    deleteConvDialog.targetConv = modelData
                                    deleteConvDialog.open()
                                }
                            }
                        }
                        TapHandler { acceptedButtons: Qt.RightButton; onTapped: convMenu.popup() }
                    }
                }
            }
        }

        // Main chat area
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Messages
            Item {
                id: chatPane
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                opacity: 1
                transform: Translate {
                    id: chatPaneShift
                    y: 0
                }

            Flickable {
                id: chatList
                anchors.fill: parent
                clip: true
                contentWidth: width
                contentHeight: msgColumn.height + padTop + padBottom
                boundsBehavior: Flickable.StopAtBounds
                boundsMovement: Flickable.StopAtBounds
                flickableDirection: Flickable.VerticalFlick
                ScrollBar.vertical: ScrollBar {
                    id: chatVBar
                    onPressedChanged: if (!pressed && chatList.stickToEnd) chatList.scrollToEnd()
                }
                readonly property int padTop: 12
                readonly property int padBottom: 12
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
                    spacing: 10

                    Repeater {
                        id: msgRepeater
                        model: chainModel
                        delegate: Item {
                            id: msgWrap
                            required property string msgId
                            readonly property var msg: page.chainMessagesById[msgId] || ({})
                            readonly property bool isStreamingThis: page.streamingId !== "" && page.streamingId === msgId
                            readonly property bool isActivelyGeneratingThis: page.generating && isStreamingThis
                            width: msgColumn.width
                            implicitHeight: msgCol.implicitHeight
                            height: implicitHeight
                            property int colWidth: Math.min(760, Math.max(280, chatList.width - 48))

                    ColumnLayout {
                        id: msgCol
                        width: msgWrap.colWidth
                        x: Math.max(0, (msgWrap.width - width) / 2)
                        spacing: 2

                    // Sender row: name + branch indicator + actions
                    RowLayout {
                        Layout.fillWidth: true
                        Label {
                            text: msgWrap.msg.role === "user" ? "You" : (page.currentConv ? modelName() : "Assistant")
                            function modelName() {
                                for (var i = 0; i < page.library.length; i++)
                                    if (page.library[i].id === page.currentConv.model_id) return page.library[i].alias
                                return "Assistant"
                            }
                            color: msgWrap.msg.role === "user" ? AppTheme.accent : AppTheme.text
                            font.weight: Font.DemiBold
                            font.pixelSize: AppTheme.fontSmall
                        }
                        Label {
                            visible: page.siblingsOf(msgWrap.msg).length > 0
                            text: "⑂ " + (1 + page.siblingsOf(msgWrap.msg).length) + " branches"
                            color: AppTheme.textFaint
                            font.pixelSize: AppTheme.fontSmall
                            MouseArea { anchors.fill: parent; onClicked: branchSheet.openFor(msgWrap.msg) }
                        }
                        Item { Layout.fillWidth: true }
                        AppButton {
                            flat: true; text: "Copy"
                            onClicked: { copyArea.text = msgWrap.msg.content || ""; copyArea.selectAll(); copyArea.copy() }
                        }
                        AppButton {
                            flat: true; visible: msgWrap.msg.role === "assistant"
                            text: "Regenerate"
                            onClicked: page.regenerate(msgWrap.msg)
                        }
                        AppButton {
                            flat: true; visible: msgWrap.msg.role === "user"
                            text: "Edit"
                            onClicked: { editDialog.targetMsg = msgWrap.msg; editDialog.open() }
                        }
                    }

                    // Bubble row
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        // Avatar
                        Rectangle {
                            Layout.alignment: Qt.AlignTop
                            width: 28; height: 28; radius: 14
                            color: msgWrap.msg.role === "user" ? AppTheme.accent : AppTheme.surfaceHi
                            border.color: msgWrap.isActivelyGeneratingThis ? AppTheme.accent
                                : msgWrap.msg.role === "user" ? AppTheme.accent : AppTheme.border
                            SequentialAnimation on opacity {
                                running: msgWrap.isActivelyGeneratingThis
                                loops: Animation.Infinite
                                NumberAnimation { to: 0.45; duration: AppTheme.motionPulse }
                                NumberAnimation { to: 1.0; duration: AppTheme.motionPulse }
                            }
                            Text {
                                anchors.centerIn: parent
                                text: msgWrap.msg.role === "user" ? "Y"
                                    : ((page.currentConv ? modelName() : "A").substring(0, 1).toUpperCase())
                                function modelName() {
                                    for (var i = 0; i < page.library.length; i++)
                                        if (page.library[i].id === page.currentConv.model_id) return page.library[i].alias
                                    return "Assistant"
                                }
                                color: msgWrap.msg.role === "user" ? AppTheme.onAccent : AppTheme.textDim
                                font.weight: Font.Bold
                                font.pixelSize: 12
                            }
                        }

                        // Bubble
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: bubbleCol.implicitHeight + 20
                            Layout.minimumHeight: bubbleCol.implicitHeight + 20
                            radius: AppTheme.radius
                            color: msgWrap.msg.role === "user" ? Qt.alpha(AppTheme.accent, 0.14) : AppTheme.surface
                            border.color: msgWrap.msg.role === "user" ? Qt.alpha(AppTheme.accent, 0.45) : AppTheme.border

                            ColumnLayout {
                                id: bubbleCol
                                anchors.fill: parent
                                anchors.margins: 10
                                spacing: 6

                                // In-bubble reasoning: collapsed preview by
                                // default, expandable with a chevron.
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    visible: msgReasoning() !== ""
                                    function msgReasoning() {
                                        return msgWrap.isStreamingThis
                                            ? page.streamReasoning : (msgWrap.msg.reasoning || "")
                                    }
                                    spacing: 2
                                    Rectangle {
                                        Layout.fillWidth: true
                                        height: 1
                                        visible: page.reasoningExpanded(msgWrap.msgId) || opacity > 0.01
                                        opacity: page.reasoningExpanded(msgWrap.msgId) ? 1 : 0
                                        color: AppTheme.border
                                        Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                    }
                                    RowLayout {
                                        id: reasoningHeader
                                        Layout.fillWidth: true
                                        spacing: 6
                                        Label {
                                            text: (page.reasoningExpanded(msgWrap.msgId) ? "▾" : "▸") + " Reasoning"
                                            color: AppTheme.textFaint
                                            font.pixelSize: AppTheme.fontSmall
                                            font.weight: Font.Medium
                                        }
                                        Label {
                                            visible: !page.reasoningExpanded(msgWrap.msgId)
                                            Layout.fillWidth: true
                                            text: page.reasoningPreview(msgWrap.isStreamingThis
                                                ? page.streamReasoning : (msgWrap.msg.reasoning || ""))
                                            color: AppTheme.textFaint
                                            font.italic: true
                                            font.pixelSize: AppTheme.fontSmall
                                            elide: Text.ElideRight
                                        }
                                        Item { Layout.fillWidth: true }
                                        HoverHandler { cursorShape: Qt.PointingHandCursor }
                                        TapHandler {
                                            onTapped: page.toggleReasoning(msgWrap.msgId)
                                        }
                                    }
                                    Label {
                                        Layout.fillWidth: true
                                        visible: page.reasoningExpanded(msgWrap.msgId) || opacity > 0.01
                                        opacity: page.reasoningExpanded(msgWrap.msgId) ? 1 : 0
                                        text: (msgWrap.isStreamingThis
                                            ? page.streamReasoning : msgWrap.msg.reasoning) || ""
                                        wrapMode: Text.WordWrap
                                        color: AppTheme.textDim
                                        font.pixelSize: AppTheme.fontSmall
                                        Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                    }
                                    Label {
                                        visible: page.reasoningExpanded(msgWrap.msgId) || opacity > 0.01
                                        opacity: page.reasoningExpanded(msgWrap.msgId) ? 1 : 0
                                        text: "▴ Collapse reasoning"
                                        color: AppTheme.textFaint
                                        font.pixelSize: AppTheme.fontSmall
                                        Behavior on opacity { NumberAnimation { duration: AppTheme.motion; easing.type: Easing.OutCubic } }
                                        HoverHandler { cursorShape: Qt.PointingHandCursor }
                                        TapHandler {
                                            onTapped: {
                                                page.toggleReasoning(msgWrap.msgId)
                                                chatList.stickToEnd = true
                                                page.pinChatToEnd()
                                            }
                                        }
                                    }
                                }

                                RowLayout {
                                    Layout.fillWidth: true
                                    visible: msgWrap.isActivelyGeneratingThis && page.streamContent === ""
                                    spacing: 6
                                    BusyIndicator { running: true; implicitWidth: 16; implicitHeight: 16 }
                                    Label {
                                        text: (msgWrap.isStreamingThis ? page.streamReasoning : (msgWrap.msg.reasoning || "")) !== "" ? "Thinking…" : "Waiting for first token…"
                                        color: AppTheme.textFaint
                                        font.italic: true
                                        font.pixelSize: AppTheme.fontSmall
                                    }
                                }

                                ChatMessageContent {
                                    Layout.fillWidth: true
                                    visible: (msgWrap.isStreamingThis ? page.streamContent : (msgWrap.msg.content || "")) !== ""
                                    content: msgWrap.isStreamingThis ? page.streamContent : (msgWrap.msg.content || "")
                                    streaming: msgWrap.isActivelyGeneratingThis
                                }

                                Label {
                                    Layout.fillWidth: true
                                    visible: (msgWrap.msg.error || "") !== ""
                                    text: "⚠ " + msgWrap.msg.error
                                    color: AppTheme.danger
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }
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
                icon: "◎"
                title: page.messagesLoading ? "Opening conversation…" : page.currentConv ? "Start the conversation" : "Select or create a chat"
                hint: page.currentConv ? "Your selected model will load when you send the first message."
                    : page.chatModels().length ? "Create a chat with a local model, or browse models to get started."
                    : "No chat models yet. Embedding models load from Library and serve /v1/embeddings via Developer API — or browse for a chat GGUF."
                actionText: page.currentConv ? "" : (page.chatModels().length ? "New chat" : "Browse models")
                onActionTriggered: {
                    if (page.chatModels().length) page.newConversation()
                    else page.openLibrary()
                }
            }
            }

            // Error bar
            Rectangle {
                Layout.fillWidth: true
                visible: page.errorText !== ""
                height: errLabel.implicitHeight + 16
                color: Qt.alpha(AppTheme.danger, 0.12)
                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 8
                    Label {
                        id: errLabel
                        Layout.fillWidth: true
                        text: page.errorText
                        color: AppTheme.danger
                        wrapMode: Text.WordWrap
                    }
                    AppButton { text: "Clear"; flat: true; onClicked: page.errorText = "" }
                }
            }

            // Composer — auto-grows with wrapped text, then scrolls internally.
            Rectangle {
                id: composerBar
                Layout.fillWidth: true
                Layout.preferredHeight: composerCol.implicitHeight + 20
                Layout.minimumHeight: 72
                color: AppTheme.bgAlt
                border.color: AppTheme.border

                ColumnLayout {
                    id: composerCol
                    // Size from content upward — do not anchors.fill, or the
                    // bar's preferredHeight and this column fight each other.
                    width: Math.min(760, parent.width - 20)
                    x: Math.max(10, (parent.width - width) / 2)
                    y: 10
                    spacing: 8

                    RowLayout {
                        visible: page.pendingAudioPath !== ""
                        Layout.fillWidth: true
                        Label {
                            Layout.fillWidth: true
                            text: "Audio: " + page.pendingAudioName
                            color: AppTheme.textDim
                            elide: Text.ElideMiddle
                            font.pixelSize: AppTheme.fontSmall
                        }
                        AppButton {
                            text: "Remove"
                            flat: true
                            onClicked: { page.pendingAudioPath = ""; page.pendingAudioName = "" }
                        }
                    }
                    RowLayout {
                        visible: page.reasoningOptions().length > 0
                        Layout.fillWidth: true
                        spacing: 8
                        Label {
                            text: "Reasoning"
                            color: AppTheme.textDim
                            font.pixelSize: AppTheme.fontSmall
                            Layout.alignment: Qt.AlignVCenter
                        }
                        AppComboBox {
                            id: composerReasoning
                            Layout.preferredWidth: 140
                            Layout.alignment: Qt.AlignVCenter
                            enabled: page.currentConv !== null && !page.generating
                            model: page.reasoningOptions()
                            textRole: "label"
                            currentIndex: page.reasoningIndex()
                            onActivated: function(i) {
                                var opts = page.reasoningOptions()
                                if (i >= 0 && i < opts.length)
                                    paramsDrawer.updateParam("reasoning_effort", opts[i].value)
                            }
                            ToolTip.visible: reasoningTip.hovered
                            ToolTip.text: page.reasoningCanDisable()
                                ? "How much the model thinks before answering. Off skips the thinking channel when this template allows it."
                                : "How much the model thinks before answering. This template always reasons; pick a lower effort for faster replies."
                            HoverHandler { id: reasoningTip }
                        }
                        Item { Layout.fillWidth: true }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        AppButton {
                            visible: page.canAttachAudio()
                            Layout.alignment: Qt.AlignBottom
                            text: "Audio"
                            enabled: page.currentConv !== null && !page.generating
                            ToolTip.visible: audioTip.hovered
                            ToolTip.text: "Attach a WAV (16 kHz mono preferred). Experimental llama.cpp audio input."
                            HoverHandler { id: audioTip }
                            onClicked: audioDialog.open()
                        }

                        // TextArea is not scrollable alone — attach it to a
                        // Flickable that grows with content up to max height.
                        Flickable {
                            id: inputFlick
                            Layout.fillWidth: true
                            Layout.alignment: Qt.AlignBottom
                            Layout.preferredHeight: {
                                var minH = 44
                                var maxH = 220
                                var h = contentHeight
                                if (h < minH) h = minH
                                if (h > maxH) h = maxH
                                return h
                            }
                            Layout.maximumHeight: 220
                            contentWidth: width
                            contentHeight: Math.max(input.implicitHeight, 44)
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds
                            flickableDirection: Flickable.VerticalFlick
                            interactive: contentHeight > height + 1

                            TextArea.flickable: AppTextArea {
                                id: input
                                enabled: page.currentConv !== null
                                wrapMode: TextArea.Wrap
                                selectByMouse: true
                                persistentSelection: true
                                placeholderText: page.currentConv
                                    ? "Message (Enter to send, Shift+Enter for newline)"
                                    : "Create a chat first"
                                background: Rectangle {
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.surface
                                    border.width: 1
                                    border.color: input.activeFocus ? AppTheme.accent : AppTheme.border
                                }
                                Keys.onReturnPressed: function(e) {
                                    if (e.modifiers & Qt.ShiftModifier) {
                                        e.accepted = false
                                        return
                                    }
                                    e.accepted = true
                                    page.send()
                                }
                                // Keep caret visible while typing past the fold.
                                onCursorRectangleChanged: {
                                    if (!inputFlick.interactive) return
                                    var y = cursorRectangle.y
                                    var bottom = y + cursorRectangle.height
                                    if (y < inputFlick.contentY)
                                        inputFlick.contentY = Math.max(0, y)
                                    else if (bottom > inputFlick.contentY + inputFlick.height)
                                        inputFlick.contentY = bottom - inputFlick.height
                                }
                            }

                            ScrollBar.vertical: ScrollBar {
                                policy: inputFlick.contentHeight > inputFlick.height
                                        ? ScrollBar.AsNeeded : ScrollBar.AlwaysOff
                            }
                        }

                        AppButton {
                            visible: !page.generating
                            Layout.alignment: Qt.AlignBottom
                            text: "Send"
                            primary: true
                            enabled: page.currentConv !== null
                                     && (input.text.trim() !== "" || page.pendingAudioPath !== "")
                            onClicked: page.send()
                        }
                        AppButton {
                            visible: page.generating
                            Layout.alignment: Qt.AlignBottom
                            text: "Stop"
                            danger: true
                            onClicked: {
                                if (page.currentConv)
                                    page.api.post("/api/v1/chat/" + page.currentConv.id + "/stop", {}, function() {})
                                page.generating = false
                            }
                        }
                    }
                }
            }
        }
    }

    FileDialog {
        id: audioDialog
        title: "Attach audio"
        fileMode: FileDialog.OpenFile
        nameFilters: ["Audio files (*.wav *.mp3 *.flac *.ogg *.m4a *.webm)", "All files (*)"]
        onAccepted: {
            var url = selectedFile.toString()
            var path = url.indexOf("file://") === 0 ? decodeURIComponent(url.replace("file://", "")) : url
            // Windows file:///C:/... — strip leading slash before drive letter.
            if (path.length >= 3 && path.charAt(0) === "/" && path.charAt(2) === ":")
                path = path.substring(1)
            page.pendingAudioPath = path
            page.pendingAudioName = path.split(/[/\\]/).pop()
        }
    }

    // Chat settings: system prompt + sampling, one drawer.
    Drawer {
        id: paramsDrawer
        edge: Qt.RightEdge
        width: 380
        height: page.height
        enter: Transition {
            NumberAnimation { property: "position"; duration: AppTheme.motionSlow; easing.type: Easing.OutCubic }
        }
        exit: Transition {
            NumberAnimation { property: "position"; duration: AppTheme.motion; easing.type: Easing.OutCubic }
        }
        background: Rectangle { color: AppTheme.bg; border.color: AppTheme.border }

        property bool loadingPrompt: false
        property var params: ({
            "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.05,
            "repeat_penalty": 1.1, "max_tokens": 8192, "reasoning_budget": 2048
        })

        function loadForConversation(conversation) {
            var defaults = {
                "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.05,
                "repeat_penalty": 1.1, "max_tokens": 8192, "reasoning_budget": 2048
            }
            var saved = conversation && conversation.params ? Object.assign({}, conversation.params) : {}
            // Previous default was 2048, which reasoning models spend entirely
            // on thought so the answer never starts. Treat that as unset.
            if (saved.max_tokens === 2048)
                delete saved.max_tokens
            params = Object.assign({}, defaults, saved)
            paramsDrawer.ensureAnswerRoom()
            loadingPrompt = true
            systemPromptArea.text = conversation ? (conversation.system || "") : ""
            loadingPrompt = false
            page.syncReasoningEffort()
        }
        function ensureAnswerRoom() {
            var budget = Number(params.reasoning_budget)
            var maxTok = Number(params.max_tokens)
            if (!(budget > 0)) return
            if (!(maxTok > budget)) {
                var next = Object.assign({}, params)
                next.max_tokens = budget + 2048
                params = next
            }
        }
        function updateParam(key, value) {
            var next = Object.assign({}, params)
            next[key] = value
            if (key === "reasoning_budget" && value > 0 && Number(next.max_tokens) <= value)
                next.max_tokens = value + 2048
            params = next
            saveParamsTimer.restart()
        }

        Flickable {
            anchors.fill: parent
            anchors.margins: AppTheme.pad
            clip: true
            contentWidth: width
            contentHeight: settingsCol.implicitHeight
            boundsBehavior: Flickable.StopAtBounds
            ColumnLayout {
                id: settingsCol
                width: parent.width
                spacing: AppTheme.gap
                Label { text: "Chat settings"; font.pixelSize: AppTheme.fontTitle; color: AppTheme.text }

                FormField {
                    visible: page.reasoningOptions().length > 0
                    Layout.fillWidth: true
                    label: "Reasoning effort"
                    hint: page.reasoningCanDisable()
                        ? "Levels come from this model's chat template. Off disables thinking when the template supports it."
                        : "Levels come from this model's chat template. Thinking cannot be turned off for this model."
                    AppComboBox {
                        width: parent.width
                        enabled: page.currentConv !== null
                        model: page.reasoningOptions()
                        textRole: "label"
                        currentIndex: page.reasoningIndex()
                        onActivated: function(i) {
                            var opts = page.reasoningOptions()
                            if (i >= 0 && i < opts.length)
                                paramsDrawer.updateParam("reasoning_effort", opts[i].value)
                        }
                    }
                }

                FormField {
                    id: reasoningBudgetField
                    visible: page.reasoningOptions().length > 0
                    Layout.fillWidth: true
                    label: "Reasoning token budget"
                    hint: "How long the model may think before it must start the answer. Thinking counts toward max output tokens and the loaded context; those are raised automatically when this budget would consume them. Takes effect on the next message."
                    AppSpinBox {
                        width: reasoningBudgetField.width
                        from: 256
                        to: 65536
                        stepSize: 256
                        editable: true
                        enabled: page.currentConv !== null
                        value: paramsDrawer.params.reasoning_budget > 0
                            ? paramsDrawer.params.reasoning_budget
                            : 2048
                        onValueModified: paramsDrawer.updateParam("reasoning_budget", value)
                    }
                }

                FormField {
                    id: systemPromptField
                    Layout.fillWidth: true
                    label: "System prompt"
                    hint: "Behavior and context this chat should keep for every response."
                    AppTextArea {
                        id: systemPromptArea
                        width: systemPromptField.width
                        height: 140
                        wrapMode: TextArea.Wrap
                        selectByMouse: true
                        placeholderText: "You are a helpful local assistant…"
                        enabled: page.currentConv !== null
                        onTextChanged: if (!paramsDrawer.loadingPrompt) saveSystemTimer.restart()
                    }
                }

                Label {
                    text: "Sampling"
                    color: AppTheme.text
                    font.weight: Font.DemiBold
                    Layout.topMargin: 4
                }

                Repeater {
                    model: [
                        { "key": "temperature", "label": "Temperature", "hint": "Sampling randomness. 0 = deterministic.", "min": 0.0, "max": 2.0, "step": 0.05 },
                        { "key": "top_p", "label": "Top-p", "hint": "Nucleus sampling threshold.", "min": 0.0, "max": 1.0, "step": 0.01 },
                        { "key": "top_k", "label": "Top-k", "hint": "Candidate pool size. 0 disables.", "min": 0, "max": 200, "step": 1 },
                        { "key": "min_p", "label": "Min-p", "hint": "Minimum token probability relative to the best token.", "min": 0.0, "max": 1.0, "step": 0.01 },
                        { "key": "repeat_penalty", "label": "Repeat penalty", "hint": "Penalize repeated tokens. 1.0 = off.", "min": 0.5, "max": 2.0, "step": 0.05 },
                        { "key": "max_tokens", "label": "Max output tokens", "hint": "Generation cap for one response, including thinking. Must stay above the reasoning budget or the answer never starts. Also limited by the context size chosen when the model was loaded.", "min": 16, "max": 65536, "step": 16 }
                    ]
                    delegate: FormField {
                        Layout.fillWidth: true
                        label: modelData.label
                        hint: modelData.hint
                        Row {
                            spacing: 8
                            AppSlider {
                                id: slider
                                width: 180
                                from: modelData.min; to: modelData.max; stepSize: modelData.step
                                value: paramsDrawer.params[modelData.key]
                                onMoved: paramsDrawer.updateParam(modelData.key, value)
                            }
                            Label {
                                text: Number(slider.value).toFixed(modelData.step < 1 ? 2 : 0)
                                color: AppTheme.textDim
                                width: 48
                            }
                        }
                    }
                }
                Label {
                    text: page.currentConv ? "Saved automatically for this chat." : "Create a chat to save settings."
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                }
            }
        }
    }

    Timer {
        id: saveParamsTimer
        interval: 400
        onTriggered: {
            if (!page.currentConv) return
            page.api.patch("/api/v1/chat/" + page.currentConv.id,
                { "params": paramsDrawer.params }, function(st) {
                    if (st === 200) page.currentConv.params = paramsDrawer.params
                })
        }
    }
    Timer {
        id: saveSystemTimer
        interval: 400
        onTriggered: {
            if (!page.currentConv) return
            page.api.patch("/api/v1/chat/" + page.currentConv.id,
                { "system": systemPromptArea.text }, function(st) {
                    if (st === 200) {
                        page.currentConv.system = systemPromptArea.text
                        page.currentConvChanged()
                    }
                })
        }
    }

    // Rename dialog
    AppDialog {
        id: renameDialog
        property var targetConv: null
        title: "Rename chat"
        modal: true
        anchors.centerIn: page
        width: 360
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextField {
            id: renameField
            width: renameDialog.availableWidth
            text: renameDialog.targetConv ? renameDialog.targetConv.title : ""
        }
        onAccepted: if (targetConv) page.api.patch("/api/v1/chat/" + targetConv.id,
            { "title": renameField.text }, function() { page.reload() })
    }

    ConfirmDialog {
        id: deleteConvDialog
        property var targetConv: null
        message: "Delete this conversation permanently?"
        confirmText: "Delete"
        onConfirmed: page.api.del("/api/v1/chat/" + targetConv.id, function() {
            if (page.currentConv && page.currentConv.id === targetConv.id) {
                page.currentConv = null
                page.chain = []
            }
            page.reload()
        })
    }

    // Edit user message → branches the conversation.
    AppDialog {
        id: editDialog
        property var targetMsg: null
        title: "Edit message (creates a branch)"
        modal: true
        anchors.centerIn: page
        width: 480
        standardButtons: Dialog.Save | Dialog.Cancel
        AppTextArea {
            id: editArea
            width: 440
            height: 160
            text: editDialog.targetMsg ? editDialog.targetMsg.content : ""
            wrapMode: TextArea.Wrap
        }
        onAccepted: if (targetMsg) {
            if (page.generating) return
            page._reloadSeq++
            page.generating = true
            page.streamingId = ""
            page.streamContent = ""
            page.streamReasoning = ""
            chatList.stickToEnd = true
            page.pinChatToEnd()
            page.startWhenModelReady(
                { "parent_id": targetMsg.parent_id, "content": editArea.text, "params": paramsDrawer.params })
        }
    }

    // Branch picker
    AppDialog {
        id: branchSheet
        property var branches: []
        function openFor(msg) {
            branches = page.siblingsOf(msg).concat([msg])
            open()
        }
        title: "Conversation branches"
        modal: true
        anchors.centerIn: page
        width: 420
        ListView {
            width: parent.width
            implicitHeight: Math.min(300, contentHeight)
            model: branchSheet.branches
            delegate: ItemDelegate {
                width: parent.width
                text: modelData.content.substring(0, 80)
                onClicked: {
                    page.chain = page.buildChain(modelData.id)
                    branchSheet.close()
                }
            }
        }
    }

    TextEdit { id: copyArea; visible: false }

    Component.onCompleted: reload()
}

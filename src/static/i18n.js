// Page language for the R9 coffee agent page: Chinese (default) or English.
// The choice is kept in localStorage ('r9_lang'). ?lang=en or ?lang=zh in the URL overrides it for that visit.
// Static elements carry data-i18n (text), data-i18n-ph (placeholder), data-i18n-title, data-i18n-aria, data-i18n-alt.
(function () {
  const D = {
    zh: {
      title: '咖啡 Agent 可视化', h1: 'OpenArm 咖啡 Agent · 仿真可视化', langTitle: '切换语言 / Switch language',
      note: '仿真演示：咖啡只用杯中棕色液面示意，没有液体模拟；抓取是吸附式简化；物体位置直接取自仿真器。',
      view3dAria: '仿真场景的 3D 视图', loading3d: '加载 3D 视图…', idle: '空闲',
      vOverview: '斜视', vOverviewTitle: '和原来的场景相机同一视角', vFront: '正面', vSide: '侧面', vTop: '俯视',
      vHead: '头部相机视角', vHeadTitle: '从头部相机的位置和视场角看，和下面的头部画面对照', vReset: '重置视角',
      showCams: '相机', showLabels: '标签', viewHint: '拖动旋转 · 滚轮缩放 · 右键平移',
      camHead: '头部相机', camLeft: '左掌相机', camRight: '右掌相机',
      liveConnecting: '实时数据：连接中…', liveOff: '实时数据：仿真未连接', liveRate: '实时数据：位姿 {p} 次/秒 · 相机 {f} 帧/秒',
      liveNote: '3D 视图按仿真器每个刚体的位姿摆放简化网格（纯色）；三路画面是 Isaac 渲染的机载相机（320×240）。',
      thObj: '物体', thPos: '位置 (m)', thState: '状态', thCoffee: '咖啡',
      instrPh: '输入指令，例如：做一杯咖啡，煮好后放到绿色出餐垫上。', modelTitle: '模型', effortTitle: '思考强度',
      run: '运行', stop: '停止', reset: '重置场景', resetTitle: '把桌面恢复到开始时的样子', historyTitle: '历史运行',
      historyOpt: '历史运行…', export: '导出', exportTitle: '导出成一个 HTML 文件',
      apiTitle: 'API 设置', backendLbl: '后端', apiKeyPh: 'sk-ant-…（留空则保持当前 key）', saveKey: '保存到本机',
      saveKeyHint1: '（写入 ', saveKeyHint2: '，权限 600，和实验室 GUI 共用一个 key；不勾只留在内存里，重启网页服务就没了）',
      baseUrlPh: '可选：代理或网关地址，留空用官方 API', modelLbl: '模型', effortLbl: '思考强度', save: '保存',
      testConn: '测试连接', testConnTitle: '用模型列表接口检查 key，不消耗 token', clearKey: '清除本次输入的 key',
      clearKeyTitle: '清除这次在网页里输入的 key（本机文件和环境变量里的不受影响）',
      apiHint: 'key 只保存在本机网页服务里，不会发回浏览器，也不写进日志和运行记录。Anthropic API 按 token 计费，页面显示的费用是按价目表的估算。也可以设置环境变量 ANTHROPIC_API_KEY 后再启动网页服务。',
      simConnecting: '仿真：连接中…', simOn: '仿真在线', simOff: '仿真未连接', simTime: '仿真时间 {s} s',
      running: '正在执行：{tool}', brewUnknown: '咖啡机：?', brewing: '咖啡机：煮咖啡中 → {cup}', noCup: '没有杯子！',
      brewState: '咖啡机：{s}', brew_idle: '空闲', brew_done: '已煮好', inLeft: '左手拿着', inRight: '右手拿着',
      backendPill: '后端：{b}', keyCurrent: '当前 key：{m}（来源：{s}）', keyNone: '当前没有 API key',
      sumApiKey: '（Anthropic API，key {m}）', sumApiNoKey: '（Anthropic API，还没有 key）', sumLocal: '（当前：Claude Code，本机）',
      saved: '已保存', savedFile: '，key 已写入本机文件（权限 600）', savedMem: '，key 只在内存里', saveFailed: '保存失败',
      testing: '正在测试…', testFailed: '测试请求失败：', cleared: '已清除本次输入的 key。现在用的是 {s} 里的 key。',
      clearedNone: '已清除，现在没有 API key。',
      stepUser: '指令', stepThink: '思考', stepTook: '用时 {d}', stepReply: '工具回复', stepDone: '结束', stepError: '错误',
      statsRunning: '运行中 · 后端 {b} · 模型 {m} · 思考强度 {e}',
      statsLive: ' · 已用 tokens 输入 {i} / 缓存读 {cr} / 缓存写 {cw} / 输出 {o} · 估算 {c}',
      budgetOf: '（预算 {b}）', stoppedBudget: ' · 超出预算，已停止',
      statsDone: '状态 {st} · 后端 {b} · 用时 {d} s · 轮数 {n} · tokens 输入 {i} / 缓存读 {cr} / 缓存写 {cw} / 输出 {o} · {cost}',
      costEst: '价目表估算 {c}', costCCown: 'Claude Code 自报 {c}',
      costPill: '费用（估算）本次 {s} · 全部 {a}',
      costPillTitle: '按 API 价目表估算，以账单为准。"本次"从这次启动网页服务算起（{ns} 次运行），"全部"是所有保存的运行记录（{na} 次）。',
      costHint: '费用都是按 API 价目表的估算，以账单为准。用 Claude Code 订阅时，这是名义金额，计入用量限额，不是账单。',
      budgetLbl: '每次运行预算', budgetPh: '美元，留空 = 不限',
      turnCost: '第 {n} 轮 · {tok} tok · {c}', turnSame: '同一轮（第 {n} 轮）',
      turnCostTitle: '这一轮模型回复：输入 {i}，缓存读 {cr}，缓存写 {cw}，输出 {o} tokens，按价目表估算 {c}',
      costApi: '估算费用（按价目表）', costCC: 'Claude Code 估算费用', startFailed: '启动失败', resetFailed: '重置失败',
      v3Connecting: '连接仿真…', v3Waiting: '等仿真启动…（3D 视图需要仿真在线）',
      v3NoMesh: '没有找到网格文件（static/meshes），先运行 export_meshes.py。现在只画坐标轴。', v3Loading: '加载模型 {e}…',
      v3Failed: '3D 视图加载失败：', v3NoWebGL: '这个浏览器打不开 3D 视图（WebGL）：',
      modeLbl: '模式', mode_sim: '仿真', mode_real: '真机', modePill: '模式：{m}', modePillErr: '（locate 误差 {e} cm）',
      modePillTitle: '仿真模式：演示自带的 13 个工具，位置直接取自仿真器，抓取吸附。真机模式：实验室真机的 12 个工具和说明，位置要用 locate 测（带误差），杯子靠手指摩擦拿住，按钮要真的按下去。',
      modeHint: '真机模式：模型拿到的工具、说明和回复与实验室真机（OpenArm Remote GUI）一样。没有物体列表，位置只能用 locate 测（带误差）；杯子只靠手指摩擦拿住；按钮要用指尖真的按下去。切换模式会把场景恢复到开始状态。',
      locErrLbl: 'locate 误差', locErrHint: '均方根，单位 cm，默认 2（R7 的误差模型：每次切换到真机模式随机一个固定偏差，占 0.87 倍，每个点再加 0.5 倍的噪声）。只在真机模式下有用。',
      noteReal: '仿真 · 真机模式：工具和回复与实验室真机一样，物体位置只能用 locate 测（带误差），抓取靠手指摩擦，按钮要真的按下去。咖啡只用棕色液面示意。',
      truthCaption: '下面的位置是仿真真值，只给人看，模型看不到。', truthTitle: '仿真真值（模型看不到）', lifted: '不在桌面上',
      truthObj: '{o}：底部 [{x}, {y}, {z}] m，倾斜 {tilt}°', truthGpL: '左手抓取点 [{x}, {y}, {z}] m',
      truthGpR: '右手抓取点 [{x}, {y}, {z}] m', truthButton: '开始键行程 {b} mm，咖啡机 {st}',
      truthBias: 'locate 本次的固定偏差 [{b}] m（误差水平 {e} cm，种子 {s}）',
      modeSwitched: '，仿真已切换到{m}模式，场景已恢复到开始状态', saving: '正在保存…', statsMode: '{m}模式 · ',
      hsSkills: '技能', hsLedger: '任务账本', hsChecker: '检查器', hsImages: '图片',
      hsHint: '只在真机模式下有用。技能：笔记 = 模型可以读成功运行的笔记；编译 = 再加 skill_pick / skill_place / skill_press，一次调用做完一段动作。任务账本：先列子目标和检查，只有检查通过才算完成。检查器：只用传感器，或再加一个看图回答是/否的小模型（Haiku）。图片：给模型的图片和最大宽度。',
      hs_skills_off: '关', hs_skills_notes: '笔记（按需读取）', hs_skills_compiled: '笔记 + 编译成工具',
      hs_ledger_off: '关', hs_ledger_on: '开', hs_checker_sensor: '只用传感器', hs_checker_vlm: '传感器 + 看图模型',
      hs_images_lab: '和实验室工具一样', hs_images_head: '只给头部相机', hs_images_min: '动作后不给图',
      statsTiming: ' · 完成时间 {c} s（模型 {m} s，机器人 {r} s，检查模型 {k} s；仿真开销 {o} s 不计）', statsHarness: ' · harness {h}',
    },
    en: {
      title: 'Coffee Agent Viewer', h1: 'OpenArm Coffee Agent · Simulation Viewer', langTitle: '切换语言 / Switch language',
      note: 'Simulation demo. Coffee is shown as a brown level, grasping is simplified, positions come from the simulator.',
      view3dAria: '3D view of the simulated scene', loading3d: 'Loading the 3D view…', idle: 'Idle',
      vOverview: 'Oblique', vOverviewTitle: 'Same angle as the former scene camera', vFront: 'Front', vSide: 'Side',
      vTop: 'Top', vHead: 'Head camera view',
      vHeadTitle: "From the head camera's position and field of view, to compare with the head picture below",
      vReset: 'Reset view', showCams: 'Cameras', showLabels: 'Labels', viewHint: 'Drag to rotate · wheel to zoom · right-drag to pan',
      camHead: 'Head camera', camLeft: 'Left palm camera', camRight: 'Right palm camera',
      liveConnecting: 'Live data: connecting…', liveOff: 'Live data: simulation offline',
      liveRate: 'Live data: poses {p}/s · cameras {f} fps',
      liveNote: "The 3D view places simplified plain-colour meshes at the simulator's pose of every rigid body. The three pictures are the onboard cameras rendered by Isaac (320×240).",
      thObj: 'Object', thPos: 'Position (m)', thState: 'State', thCoffee: 'Coffee',
      instrPh: 'Type an instruction, for example: Make a coffee in the red mug and serve it on the coaster.',
      modelTitle: 'Model', effortTitle: 'Effort', run: 'Run', stop: 'Stop', reset: 'Reset scene',
      resetTitle: 'Put the table back as it was at the start', historyTitle: 'Past runs', historyOpt: 'Past runs…',
      export: 'Export', exportTitle: 'Export as one HTML file',
      apiTitle: 'API settings', backendLbl: 'Backend', apiKeyPh: 'sk-ant-… (leave empty to keep the current key)',
      saveKey: 'Save on this computer', saveKeyHint1: ' (written to ',
      saveKeyHint2: ' with mode 600, the same key file as the lab GUI. Unticked, the key stays in memory only and is gone when the web service restarts.)',
      baseUrlPh: 'Optional proxy or gateway address. Empty uses the official API.', modelLbl: 'Model', effortLbl: 'Effort',
      save: 'Save', testConn: 'Test connection', testConnTitle: 'Checks the key with the models list, uses no tokens',
      clearKey: 'Clear the key entered here',
      clearKeyTitle: 'Clears the key typed on this page (the local file and the environment variable are not touched)',
      apiHint: 'The key stays in the local web service. It is never sent back to the browser and never written to logs or run records. The Anthropic API bills per token, and the cost shown is an estimate from the price list. You can also set ANTHROPIC_API_KEY before starting the web service.',
      simConnecting: 'Sim: connecting…', simOn: 'Sim online', simOff: 'Sim offline', simTime: 'Sim time {s} s',
      running: 'Running: {tool}', brewUnknown: 'Coffee machine: ?', brewing: 'Coffee machine: brewing → {cup}',
      noCup: 'no cup!', brewState: 'Coffee machine: {s}', brew_idle: 'idle', brew_done: 'done',
      inLeft: 'in the left hand', inRight: 'in the right hand', backendPill: 'Backend: {b}',
      keyCurrent: 'Current key: {m} (source: {s})', keyNone: 'No API key set', sumApiKey: '(Anthropic API, key {m})',
      sumApiNoKey: '(Anthropic API, no key yet)', sumLocal: '(current: Claude Code, local)',
      saved: 'Saved', savedFile: ', key written to the local file (mode 600)', savedMem: ', key kept in memory only',
      saveFailed: 'Saving failed', testing: 'Testing…', testFailed: 'Test request failed: ',
      cleared: 'Cleared the key entered here. Now using the key from {s}.', clearedNone: 'Cleared. No API key is set now.',
      stepUser: 'Instruction', stepThink: 'Thinking', stepTook: 'took {d}', stepReply: 'Tool reply', stepDone: 'Finished',
      stepError: 'Error', statsRunning: 'Running · backend {b} · model {m} · effort {e}',
      statsLive: ' · tokens so far in {i} / cache read {cr} / cache write {cw} / out {o} · estimate {c}',
      budgetOf: ' (budget {b})', stoppedBudget: ' · stopped by the budget',
      statsDone: 'Status {st} · backend {b} · time {d} s · turns {n} · tokens in {i} / cache read {cr} / cache write {cw} / out {o} · {cost}',
      costEst: 'price-list estimate {c}', costCCown: "Claude Code's own figure {c}",
      costPill: 'Cost (est.) this session {s} · all runs {a}',
      costPillTitle: 'Estimated from the API price list, the invoice is authoritative. "This session" counts since this web service started ({ns} runs), "all runs" every saved run ({na}).',
      costHint: 'Costs are estimates from the API price list, and the invoice is authoritative. On a Claude Code subscription this is a notional figure that counts toward usage limits, not a bill.',
      budgetLbl: 'Budget per run', budgetPh: 'USD, empty = no limit',
      turnCost: 'turn {n} · {tok} tok · {c}', turnSame: 'same turn ({n})',
      turnCostTitle: 'This model response: input {i}, cache read {cr}, cache write {cw}, output {o} tokens, {c} at list prices',
      costApi: 'estimated cost (price list)', costCC: 'Claude Code estimated cost', startFailed: 'Could not start',
      resetFailed: 'Reset failed', v3Connecting: 'Connecting to the simulation…',
      v3Waiting: 'Waiting for the simulation… (the 3D view needs it online)',
      v3NoMesh: 'No mesh files found (static/meshes). Run export_meshes.py first. Only axes are drawn now.',
      v3Loading: 'Loading model {e}…', v3Failed: 'The 3D view failed to load: ',
      v3NoWebGL: 'This browser cannot open the 3D view (WebGL): ',
      modeLbl: 'Mode', mode_sim: 'simulation', mode_real: 'real-robot', modePill: 'Mode: {m}', modePillErr: ' (locate error {e} cm)',
      modePillTitle: 'Simulation mode: the demo\'s 13 tools, positions straight from the simulator, assisted grasp. Real-robot mode: the lab robot\'s 12 tools and instructions, positions only from locate (with error), cups held by finger friction, the button must really be pushed.',
      modeHint: 'Real-robot mode: the model gets the same tools, instructions and replies as on the lab robot (OpenArm Remote GUI). There is no object list, positions come only from locate (with error), cups are held by finger friction only, and the button must be pushed with a fingertip. Switching the mode puts the scene back to its start.',
      locErrLbl: 'locate error', locErrHint: 'Root-mean-square, in cm, default 2 (R7\'s error model: a random fixed bias of 0.87 of the level each time the real-robot mode is switched on, plus noise of 0.5 of the level per point). Used in the real-robot mode only.',
      noteReal: 'Simulation, real-robot mode: the lab robot\'s tools and replies, positions only from locate (with error), friction grasp, the button must really be pushed. Coffee is shown as a brown level.',
      truthCaption: 'The positions below are ground truth from the simulator, for people only. The model never sees them.',
      truthTitle: 'Ground truth (hidden from the model)', lifted: 'off the table',
      truthObj: '{o}: bottom [{x}, {y}, {z}] m, tilt {tilt}°', truthGpL: 'left grasp point [{x}, {y}, {z}] m',
      truthGpR: 'right grasp point [{x}, {y}, {z}] m', truthButton: 'start button travel {b} mm, machine {st}',
      truthBias: 'locate bias of this session [{b}] m (level {e} cm, seed {s})',
      modeSwitched: ', the simulation switched to the {m} mode and the scene is back at its start', saving: 'Saving…',
      statsMode: '{m} mode · ',
      hsSkills: 'Skills', hsLedger: 'Task ledger', hsChecker: 'Checker', hsImages: 'Pictures',
      hsHint: 'Real-robot mode only. Skills: notes = the model can read notes from successful runs; compiled = also skill_pick / skill_place / skill_press, one call per motion segment. Ledger: sub-goals with checks first, only a passed check marks one done. Checker: sensors only, or also a small model (Haiku) that answers yes/no from the pictures. Pictures: which pictures the model gets and their largest width.',
      hs_skills_off: 'off', hs_skills_notes: 'notes (on demand)', hs_skills_compiled: 'notes + compiled tools',
      hs_ledger_off: 'off', hs_ledger_on: 'on', hs_checker_sensor: 'sensors only', hs_checker_vlm: 'sensors + picture model',
      hs_images_lab: "as the lab's tools", hs_images_head: 'head camera only', hs_images_min: 'none after motions',
      statsTiming: ' · completion {c} s (model {m} s, robot {r} s, checker model {k} s; simulator overhead {o} s left out)',
      statsHarness: ' · harness {h}',
    },
  };
  const OBJ = {
    zh: { mug_red: '红色马克杯', mug_cream: '米白马克杯', paper_cup: '纸杯', pitcher: '奶壶', scale: '电子秤', kettle: '电热水壶', coffee_machine: '咖啡机' },
    en: { mug_red: 'red mug', mug_cream: 'cream mug', paper_cup: 'paper cup', pitcher: 'milk pitcher', scale: 'scale', kettle: 'electric kettle', coffee_machine: 'coffee machine' },
  };
  const CAM = {
    zh: { overview: '全景', head: '头部', left_wrist: '左掌', right_wrist: '右掌', locate: 'locate 标记点' },
    en: { overview: 'Overview', head: 'Head', left_wrist: 'Left palm', right_wrist: 'Right palm', locate: 'locate marks' },
  };
  const TOOL = {
    zh: { observe: '观察', look: '看相机', get_robot_state: '读机器人状态', move_to: '移动到', move_grasp_point: '微调抓取点',
      set_gripper: '夹爪开合', go_to_pose: '回到姿态', hold_all: '全部停住', find_objects: '找物体', pick: '抓取', place: '放置',
      press_button: '按按钮', wait: '等待', locate: '测位置', calibrate_camera: '相机标定', move_joints: '转关节',
      execute_trajectory: '执行轨迹', skill_pick: '技能：抓起', skill_place: '技能：放下', skill_press: '技能：按键',
      read_scale: '读秤', load_skill: '读技能笔记', ledger_plan: '任务账本：计划', ledger_read: '任务账本：查看',
      ledger_check: '任务账本：检查' },
    en: { observe: 'Observe', look: 'Look', get_robot_state: 'Read robot state', move_to: 'Move to',
      move_grasp_point: 'Nudge grasp point', set_gripper: 'Gripper', go_to_pose: 'Go to pose', hold_all: 'Hold all',
      find_objects: 'Find objects', pick: 'Pick', place: 'Place', press_button: 'Press button', wait: 'Wait',
      locate: 'Locate', calibrate_camera: 'Camera calibration', move_joints: 'Move joints', execute_trajectory: 'Trajectory',
      skill_pick: 'Skill: pick', skill_place: 'Skill: place', skill_press: 'Skill: press', read_scale: 'Read scale',
      load_skill: 'Load skill note', ledger_plan: 'Ledger: plan', ledger_read: 'Ledger: read', ledger_check: 'Ledger: check' },
  };

  function initial() {
    const q = new URLSearchParams(location.search).get('lang');
    if (q === 'en' || q === 'zh') return q;
    try { const s = localStorage.getItem('r9_lang'); if (s === 'en' || s === 'zh') return s; } catch (e) { /* storage blocked */ }
    return 'zh';
  }

  const listeners = [];
  const I = {
    lang: initial(),
    t(key, vars) {
      let s = D[I.lang][key] ?? D.zh[key] ?? key;
      if (vars) for (const [k, v] of Object.entries(vars)) s = s.split('{' + k + '}').join(String(v));
      return s;
    },
    obj: k => OBJ[I.lang][k] || k,
    cam: k => CAM[I.lang][k] || k,
    tool: k => TOOL[I.lang][k] || k,
    apply(root = document) {
      document.documentElement.lang = I.lang === 'en' ? 'en' : 'zh-CN';
      document.title = I.t('title');
      for (const el of root.querySelectorAll('[data-i18n]')) el.textContent = I.t(el.dataset.i18n);
      for (const el of root.querySelectorAll('[data-i18n-ph]')) el.placeholder = I.t(el.dataset.i18nPh);
      for (const el of root.querySelectorAll('[data-i18n-title]')) el.title = I.t(el.dataset.i18nTitle);
      for (const el of root.querySelectorAll('[data-i18n-aria]')) el.setAttribute('aria-label', I.t(el.dataset.i18nAria));
      for (const el of root.querySelectorAll('[data-i18n-alt]')) el.alt = I.t(el.dataset.i18nAlt);
      for (const el of root.querySelectorAll('[data-l]')) el.classList.toggle('on', el.dataset.l === I.lang);
    },
    set(lang) {
      I.lang = lang === 'en' ? 'en' : 'zh';
      try { localStorage.setItem('r9_lang', I.lang); } catch (e) { /* storage blocked */ }
      const u = new URL(location.href);                      // the switch wins over a ?lang= in the address
      if (u.searchParams.has('lang')) { u.searchParams.delete('lang'); history.replaceState(null, '', u); }
      I.apply();
      for (const f of listeners) { try { f(I.lang); } catch (e) { console.warn(e); } }
    },
    onChange(f) { listeners.push(f); },
  };
  window.R9I18N = I;
})();

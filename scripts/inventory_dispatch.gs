// Apps Script의 스크립트 속성에 GITHUB_TOKEN을 저장하고 installInventoryTimer를 한 번 실행합니다.
const WORKFLOW_URL = 'https://api.github.com/repos/MoDuTa/ai-backend/actions/workflows/collect-realtime.yml';
const SLOT_MS = 10 * 60 * 1000;
const HANDLER = 'dispatchInventory';
const SLOT_KEY = 'INVENTORY_LAST_ATTEMPT_SLOT';

function githubRequest_(token, dispatch) {
  const options = {
    method: dispatch ? 'post' : 'get',
    headers: {
      Authorization: 'Bearer ' + token,
      Accept: 'application/vnd.github+json'
    },
    muteHttpExceptions: true, ㄱ
    followRedirects: false
  };
  if (dispatch) {
    options.contentType = 'application/json';
    options.payload = JSON.stringify({ref: 'develop', inputs: {kind: 'inventory'}});
  }
  return UrlFetchApp.fetch(WORKFLOW_URL + (dispatch ? '/dispatches' : ''), options);
}

function token_(properties) {
  const token = (properties.getProperty('GITHUB_TOKEN') || '').trim();
  if (!token) throw new Error('프로젝트 설정의 스크립트 속성에 GITHUB_TOKEN을 등록하세요.');
  return token;
}

// 설치 전 조회만 수행합니다. 실제 쓰기 권한은 첫 예약 호출에서 확인됩니다.
function checkConnection() {
  const token = token_(PropertiesService.getScriptProperties());
  const response = githubRequest_(token, false);
  if (response.getResponseCode() !== 200) {
    throw new Error('워크플로우 조회 실패: HTTP ' + response.getResponseCode());
  }
  const workflow = JSON.parse(response.getContentText());
  if (workflow.state !== 'active') throw new Error('워크플로우 상태: ' + workflow.state);
  console.log('연결 확인: ' + workflow.path);
}

function installInventoryTimer() {
  checkConnection();
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    if (ScriptApp.getProjectTriggers().some(t => t.getHandlerFunction() === HANDLER)) {
      console.log('이 계정에 이미 재고 호출 트리거가 있습니다.');
      return;
    }
    // 설치 중인 회차는 건너뛰고 다음 00·10·20·30·40·50분 경계부터 시작합니다.
    PropertiesService.getScriptProperties().setProperty(SLOT_KEY, String(Math.floor(Date.now() / SLOT_MS)));
    ScriptApp.newTrigger(HANDLER).timeBased().everyMinutes(1).create();
    console.log('설치 완료. 다음 10분 회차부터 호출합니다.');
  } finally {
    lock.releaseLock();
  }
}

function dispatchInventory() {
  const lock = LockService.getScriptLock();
  if (!lock.tryLock(1000)) return;
  try {
    const slot = Math.floor(Date.now() / SLOT_MS);
    const properties = PropertiesService.getScriptProperties();
    if (Number(properties.getProperty(SLOT_KEY)) >= slot) return;
    const token = token_(properties);
    const label = Utilities.formatDate(new Date(slot * SLOT_MS), 'Asia/Seoul', 'yyyy-MM-dd HH:mm');

    // POST 응답을 잃어도 GitHub가 이미 접수했을 수 있어, 전송 전에 회차를 기록합니다.
    // 지난 시각의 실제 재고는 재조회할 수 없으므로 밀린 회차를 소급 호출하지 않습니다.
    properties.setProperty(SLOT_KEY, String(slot));
    const response = githubRequest_(token, true);
    const status = response.getResponseCode();
    if (status < 200 || status >= 300) {
      throw new Error(label + ' KST · GitHub 호출 실패: HTTP ' + status);
    }
    console.log(label + ' KST · GitHub 재고 수집 요청 접수: HTTP ' + status);
  } finally {
    lock.releaseLock();
  }
}

// 설치한 계정으로 실행합니다. 다른 작업의 트리거는 유지합니다.
function stopInventoryTimer() {
  ScriptApp.getProjectTriggers()
    .filter(t => t.getHandlerFunction() === HANDLER)
    .forEach(t => ScriptApp.deleteTrigger(t));
  console.log('재고 호출 트리거를 중지했습니다.');
}

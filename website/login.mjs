import {icon} from './course.mjs';

export const cloudOrigin='https://ai-notes-6fe1288-classroom.firmblossom256.chatgpt.site';
export function login(){
  return `<dialog id="account" aria-labelledby="account-title">
    <div class="dialog-title">${icon('Cloud',21)}<strong id="account-title">学员账号</strong>
      <button class="icon-btn" data-close aria-label="关闭账号窗口">${icon('X',20)}</button></div>
    <div class="account-content">
      <section id="guest-panel">
        <h2>换一台设备，接着学</h2>
        <p>使用同一个 ChatGPT 账号，手机和电脑可以接着看讲义、订正错题、修改实验代码。首次登录即可开始同步。</p>
        <a id="join" class="primary" target="_top" href="${cloudOrigin}/">注册或登录</a>
        <p class="account-sub">原站仍可免登录学习。访客记录保留在原浏览器，登录后可以选择合并。</p>
      </section>
      <section id="member-panel" hidden>
        <h2 id="member-name"></h2>
        <p id="sync-message" role="status"></p>
        <div class="account-buttons">
          <button type="button" class="primary" id="sync-now">${icon('RefreshCw',16)}立即同步</button>
          <a id="leave" target="_top" href="${cloudOrigin}/signout-with-chatgpt?return_to=%2Foffline">退出登录</a>
        </div>
        <div id="conflicts"></div>
      </section>
      <section class="transfer">
        <h3 id="backup-title">本机学习记录</h3>
        <p id="record-stats"></p>
        <div class="account-buttons">
          <button type="button" class="secondary" id="take-local" hidden>${icon('Import',16)}导入本机访客记录</button>
          <button type="button" class="secondary" id="backup">${icon('Download',16)}导出备份</button>
          <button type="button" id="load-backup" hidden>从文件导入</button>
          <input type="file" accept=".json,application/json" id="backup-file" hidden>
        </div>
        <div id="incoming" hidden>
          <p id="incoming-text"></p>
          <label><input type="checkbox" id="include-code"> 一并导入实验代码</label>
          <div class="account-buttons"><button class="primary" id="accept-import">确认合并</button>
          <button id="skip-import">取消</button></div>
        </div>
        <p id="account-notice" role="status"></p>
        <p class="account-sub">备份含学习记录和代码，请妥善保管。云端版会自动同步修改过的代码，请勿写入密码、密钥或个人隐私。运行输出和图表不会上传。</p>
      </section>
    </div>
  </dialog>`;
}

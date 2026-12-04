import { useCallback, useEffect, useState } from "react";
import Auth from "./Auth";
import Dashboard from "./Dashboard";
import { api, session, setUnauthorizedHandler } from "./api";

// Root component: keeps the session and shows the login or the dashboard
function App() {
  const [token, setToken] = useState(() => session.token());
  const [user, setUser] = useState(() => session.user());
  const [checking, setChecking] = useState(Boolean(session.token()));

  // Clears the saved session
  const logout = useCallback(() => {
    session.clear();
    setToken(null);
    setUser(null);
  }, []);

  // Saves the token and user after logging in
  function handleLogin(data) {
    session.save(data.access_token, data.user);
    setToken(data.access_token);
    setUser(data.user);
  }

  // Deletes the account and logs out
  async function deleteAccount() {
    await api("/account", { method: "DELETE" });
    logout();
  }

  useEffect(() => {
    setUnauthorizedHandler(logout);
  }, [logout]);

  useEffect(() => {
    if (!session.token()) return;
    api("/me")
      .then((freshUser) => setUser(freshUser))
      .catch(() => {})
      .finally(() => setChecking(false));
  }, []);

  if (checking) return <div className="page-loading">Loading…</div>;
  if (!token) return <Auth onLogin={handleLogin} />;
  return <Dashboard user={user} onLogout={logout} onDeleteAccount={deleteAccount} />;
}

export default App;

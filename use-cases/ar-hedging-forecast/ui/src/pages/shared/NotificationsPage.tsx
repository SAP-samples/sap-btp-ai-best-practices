import { useEffect, useState } from "react";
import { WorkbenchPage } from "../../components/WorkbenchPage";
import { useNavigate } from "react-router";
import {
  BusyIndicator,
  Button,
  Input,
  MessageStrip,
  ObjectStatus,
  Tab,
  TabContainer,
  Title
} from "@ui5/webcomponents-react";

import { api } from "../../services/workbenchApi";
import { useUserSession } from "../../state/UserSessionContext";
import type { NotificationItem } from "../../types/workbench";
import { fmtTimestamp, ROLE_LABELS } from "../../utils/format";

export default function NotificationsPage() {
  const navigate = useNavigate();
  const {
    activeRole,
    notifications,
    unreadCount,
    refreshNotifications,
    setSelectedCycle
  } = useUserSession();

  const [loading, setLoading] = useState(false);
  const [replyDrafts, setReplyDrafts] = useState<Record<string, string>>({});
  const [toast, setToast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    void refreshNotifications().finally(() => setLoading(false));
  }, [refreshNotifications]);

  const unread = notifications.filter((n) => !n.is_read);
  const readHistory = notifications.filter((n) => n.is_read);

  const handleMarkReadOrReply = async (item: NotificationItem, sendReply: boolean) => {
    const text = sendReply ? (replyDrafts[item.notification_id] || "").trim() : "";
    if (sendReply && text.length < 2) {
      setError("Please type a reply message before sending.");
      return;
    }
    setError(null);
    try {
      await api.readOrReplyNotification(item.notification_id, text || undefined);
      setReplyDrafts((prev) => ({ ...prev, [item.notification_id]: "" }));
      await refreshNotifications();
      setToast(sendReply ? "Reply sent and notification marked as read." : "Notification marked as read.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update notification");
    }
  };

  const openTargetCycle = (item: NotificationItem) => {
    setSelectedCycle(item.origin_cycle);
    if (activeRole === "business_partner") {
      navigate("/bp/submission");
    } else if (activeRole === "hedge_manager") {
      navigate(`/hm/consolidation/${item.company_code}`);
    }
  };

  const renderCard = (item: NotificationItem) => {
    const kindState =
      item.kind === "REJECTION"
        ? "Negative"
        : item.kind === "APPROVAL"
          ? "Positive"
          : item.kind === "NUDGE"
            ? "Critical"
            : "Information";

    return (
      <div
        key={item.notification_id}
        className="surface-card"
        style={{
          borderLeft: `4px solid ${
            item.is_read ? "var(--app-text-muted)" : item.kind === "REJECTION" ? "var(--app-negative)" : "var(--app-brand)"
          }`
        }}
      >
        <div className="surface-header" style={{ marginBottom: "0.45rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
            <Title level="H5">{item.title}</Title>
            <ObjectStatus state={kindState}>{item.kind}</ObjectStatus>
            <span className="role-badge">
              {item.company_code} · Cycle {item.origin_cycle}
            </span>
          </div>
          <span className="muted">{fmtTimestamp(item.created_at)}</span>
        </div>

        <p style={{ margin: "0 0 0.65rem", lineHeight: 1.5, whiteSpace: "pre-wrap" }}>
          {item.message}
        </p>

        <div className="muted" style={{ marginBottom: "0.65rem" }}>
          From <strong>{item.sender_user}</strong> ({item.sender_role})
          {item.is_read && item.read_at ? ` · Read ${fmtTimestamp(item.read_at)}` : ""}
        </div>

        {item.reply_text && (
          <MessageStrip design="Positive" hideCloseButton style={{ marginBottom: "0.65rem" }}>
            <strong>Your reply:</strong> {item.reply_text}
          </MessageStrip>
        )}

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
          {activeRole !== "auditor" && (
            <>
              <Input
                placeholder="Write a reply..."
                value={replyDrafts[item.notification_id] ?? ""}
                onInput={(e) =>
                  setReplyDrafts((prev) => ({
                    ...prev,
                    [item.notification_id]: e.target.value
                  }))
                }
                style={{ flex: "1 1 260px" }}
              />
              <Button
                design="Emphasized"
                style={{ flexShrink: 0 }}
                onClick={() => void handleMarkReadOrReply(item, true)}
              >
                Send Reply
              </Button>
              {!item.is_read && (
                <Button
                  design="Default"
                  style={{ flexShrink: 0 }}
                  onClick={() => void handleMarkReadOrReply(item, false)}
                >
                  Mark as Read
                </Button>
              )}
            </>
          )}
          <Button
            design="Transparent"
            icon="navigation-right-arrow"
            style={{ flexShrink: 0 }}
            onClick={() => openTargetCycle(item)}
          >
            Open Cycle {item.origin_cycle}
          </Button>
        </div>
      </div>
    );
  };

  if (loading && notifications.length === 0) {
    return <BusyIndicator active className="content-loading" />;
  }

  return (
    <WorkbenchPage
      title={<>Notification Center — {ROLE_LABELS[activeRole]}</>}
      subtitle={<>Review unread messages in full detail, reply to reminders or revision requests, and inspect past notifications.</>}
      actions={<><Button icon="refresh" onClick={() => void refreshNotifications()}>
          Refresh
        </Button></>}
    >
      

      {toast && (
        <MessageStrip design="Positive" onClose={() => setToast(null)}>
          {toast}
        </MessageStrip>
      )}
      {error && (
        <MessageStrip design="Negative" onClose={() => setError(null)}>
          {error}
        </MessageStrip>
      )}

      <div className="surface-card">
        <TabContainer collapsed={false}>
          <Tab text={`Unread (${unreadCount})`} selected>
            <div className="page-stack" style={{ paddingTop: "0.85rem" }}>
              {unread.length === 0 ? (
                <MessageStrip design="Positive" hideCloseButton>
                  You are all caught up — no unread notifications.
                </MessageStrip>
              ) : (
                unread.map(renderCard)
              )}
            </div>
          </Tab>

          <Tab text={`Read / Past (${readHistory.length})`}>
            <div className="page-stack" style={{ paddingTop: "0.85rem" }}>
              {readHistory.length === 0 ? (
                <p className="muted">No past read notifications yet.</p>
              ) : (
                readHistory.map(renderCard)
              )}
            </div>
          </Tab>
        </TabContainer>
      </div>
    </WorkbenchPage>
  );
}

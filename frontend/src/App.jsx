import React, { useState, useRef, useEffect } from "react";
import axios from "axios";
import Sidebar from "./components/Sidebar";
import ChatWindow from "./components/ChatWindow";
import FooterInput from "./components/FooterInput";
import "./index.css";

const API_BASE = "http://127.0.0.1:8000";

export default function App() {
  const [darkMode, setDarkMode] = useState(() => {
    return localStorage.getItem("theme") === "dark";
  });

  const [chats, setChats] = useState(() => {
    try {
      const raw = localStorage.getItem("chats_v1");
      return raw ? JSON.parse(raw) : {};
    } catch {
      return {};
    }
  });

  const [activeChatId, setActiveChatId] = useState(() => {
    return localStorage.getItem("activeChatId") || "";
  });

  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [showKeyboard, setShowKeyboard] = useState(false);

  const [currentPDF, setCurrentPDF] = useState(() => {
    return localStorage.getItem("currentPDF") || "";
  });

  const audioCacheRef = useRef({});
  const currentAudioRef = useRef(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playingText, setPlayingText] = useState("");

  // Ensure at least one chat exists
  useEffect(() => {
    if (Object.keys(chats).length === 0) {
      const id = Date.now().toString();
      setChats({ [id]: { title: "New Chat", messages: [], pdf: "" } });
      setActiveChatId(id);
    } else if (!activeChatId) {
      setActiveChatId(Object.keys(chats)[0]);
    }
  }, []);

  useEffect(() => {
    localStorage.setItem("chats_v1", JSON.stringify(chats));
  }, [chats]);

  useEffect(() => {
    if (activeChatId) localStorage.setItem("activeChatId", activeChatId);
  }, [activeChatId]);

  useEffect(() => {
    localStorage.setItem("currentPDF", currentPDF || "");
  }, [currentPDF]);

  // ✅ FIX: Toggle dark class on <html> so CSS vars + Tailwind dark: both work
  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    localStorage.setItem("theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  // Create new chat
  const createNewChat = () => {
    const id = Date.now().toString();
    setChats((prev) => ({
      ...prev,
      [id]: { title: "New Chat", messages: [], pdf: currentPDF },
    }));
    setActiveChatId(id);
  };

  // ✅ FIX: deleteChat — no stale closure, set next activeChatId inside setChats
  const deleteChat = (id) => {
    setChats((prev) => {
      const copy = { ...prev };
      delete copy[id];
      const remaining = Object.keys(copy);
      setActiveChatId(remaining[0] || "");
      return copy;
    });
  };

  const appendMessageToActiveChat = (msg) => {
    if (!activeChatId) return;
    setChats((prev) => {
      const chat = prev[activeChatId];
      if (!chat) return prev;
      const updated = { ...chat, messages: [...chat.messages, msg] };
      return { ...prev, [activeChatId]: updated };
    });
  };

  const updateActiveChatMeta = (meta) => {
    if (!activeChatId) return;
    setChats((prev) => {
      const chat = prev[activeChatId];
      if (!chat) return prev;
      const updated = { ...chat, ...meta };
      return { ...prev, [activeChatId]: updated };
    });
  };

  // AUDIO
  const playAudioForText = async (text) => {
    if (!text) return;

    try {
      if (isPlaying && playingText === text) {
        if (currentAudioRef.current) {
          currentAudioRef.current.pause();
          currentAudioRef.current.currentTime = 0;
        }
        setIsPlaying(false);
        setPlayingText("");
        return;
      }

      if (currentAudioRef.current) {
        currentAudioRef.current.pause();
        currentAudioRef.current.currentTime = 0;
      }

      setIsPlaying(false);
      setPlayingText("");

      let url = audioCacheRef.current[text];
      if (!url) {
        const res = await axios.post(`${API_BASE}/tts`, { text });
        url = res.data.url;
        audioCacheRef.current[text] = url;
      }

      const audio = new Audio(url);
      currentAudioRef.current = audio;
      setPlayingText(text);
      setIsPlaying(true);

      audio.play().catch(() => {
        setIsPlaying(false);
      });

      audio.onended = () => {
        setIsPlaying(false);
        setPlayingText("");
        currentAudioRef.current = null;
      };
    } catch {
      setIsPlaying(false);
      setPlayingText("");
    }
  };

  // ✅ FIX: askQuestion — check botMsgCount BEFORE appending, avoid stale closure
  const askQuestion = async ({ question: q, pdfOverride } = {}) => {
    const text = q ?? question;
    if (!text.trim()) return;

    if (!currentPDF && !pdfOverride) {
      alert("ದಯವಿಟ್ಟು ಮೊದಲು PDF upload ಮಾಡಿ.");
      return;
    }

    const pdfToUse = pdfOverride || currentPDF;

    // ✅ Capture botMsgCount BEFORE any state update (fresh from current chats)
    const existingBotCount =
      chats[activeChatId]?.messages.filter((m) => m.role === "bot").length || 0;

    appendMessageToActiveChat({ role: "user", text });

    setLoading(true);
    setQuestion("");

    try {
      const res = await axios.post(`${API_BASE}/query`, {
        question: text,
        pdf: pdfToUse,
      });

      // ✅ FIX: res.data.answer is now a plain string (fixed in main.py)
      const ans =
        typeof res.data.answer === "string"
          ? res.data.answer
          : "ಕ್ಷಮಿಸಿ, ಮಾಹಿತಿ ದೊರೆಯಲಿಲ್ಲ.";

      appendMessageToActiveChat({ role: "bot", text: ans });

      // Set chat title from very first bot reply
      if (existingBotCount === 0) {
        const title =
          ans.slice(0, 40).replace(/\n/g, " ") + (ans.length > 40 ? "..." : "");
        updateActiveChatMeta({ title });
      }
    } catch {
      appendMessageToActiveChat({
        role: "bot",
        text: "ಸರ್ವರ್‌ನಲ್ಲಿ ತಪ್ಪು — ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.",
      });
    } finally {
      setLoading(false);
    }
  };

  const uploadPDF = async (file) => {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    const base = file.name.replace(/\.pdf$/i, "");

    try {
      const res = await axios.post(`${API_BASE}/upload_pdf`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setCurrentPDF(base);
      updateActiveChatMeta({ pdf: base });
      alert(res.data.message || "PDF uploaded!");
    } catch {
      alert("PDF upload failed.");
    }
  };

  return (
    // ✅ FIX: removed darkMode class from here — dark is now on <html> via useEffect
    <div className="flex h-screen overflow-x-hidden">
      <Sidebar
        chats={chats}
        activeChatId={activeChatId}
        setActiveChatId={setActiveChatId}
        createNewChat={createNewChat}
        deleteChat={deleteChat}
        currentPDF={currentPDF}
        uploadPDF={uploadPDF}
        darkMode={darkMode}
        setDarkMode={setDarkMode}
      />

      <div className="flex-1 flex flex-col bg-gray-50 dark:bg-gray-900">
        <ChatWindow
          messages={chats[activeChatId]?.messages || []}
          playAudioForText={playAudioForText}
          isPlaying={isPlaying}
          playingText={playingText}
          loading={loading}
        />

        <FooterInput
          question={question}
          setQuestion={setQuestion}
          askQuestion={askQuestion}
          showKeyboard={showKeyboard}
          setShowKeyboard={setShowKeyboard}
          playAudioForText={() => {
            const msgs = chats[activeChatId]?.messages || [];
            const lastBot = [...msgs].reverse().find((m) => m.role === "bot");
            if (lastBot) playAudioForText(lastBot.text);
          }}
          isPlaying={isPlaying}
          darkMode={darkMode}
        />
      </div>
    </div>
  );
}

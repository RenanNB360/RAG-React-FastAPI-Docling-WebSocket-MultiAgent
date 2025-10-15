import React, { useState, useEffect, useRef } from 'react';
import './Chat.css';

function Chat() {
    const [messages, setMessages] = useState([]);
    const [input, setInput] = useState('');
    const [isConnected, setIsConnected] = useState(false);
    const [isProcessing, setIsProcessing] = useState(false);
    const ws = useRef(null);
    const chatboxRef = useRef(null);

    const FASTAPI_RAG_WEBSOCKET_URL = "ws://127.0.0.1:8000/ws/chat"; 

    useEffect(() => {
        ws.current = new WebSocket(FASTAPI_RAG_WEBSOCKET_URL);

        ws.current.onopen = () => {
            console.log("Conectado ao servidor FastAPI RAG");
            setIsConnected(true);
        };

        ws.current.onmessage = (event) => {
            console.log("Recebido do FastAPI RAG:", event.data);
            let messageText = event.data;

            if (messageText.includes("Welcome to the Multi-Agent RAG system!")) {
                setMessages((prev) => [...prev, { type: 'system', text: messageText }]);
                setIsProcessing(false);
            } else if (messageText.includes("Processing your question...")) {
                setMessages((prev) => [...prev, { type: 'system', text: messageText }]);
                setIsProcessing(true);
            } else if (messageText.includes("Error:")) {
                setMessages((prev) => [...prev, { type: 'error', text: messageText }]);
                setIsProcessing(false);
            } else {
                // MODIFICAÇÃO: Aqui é onde garantimos que a resposta principal do RAG
                // é tratada como 'rag_response' e reseta 'isProcessing'.
                setMessages((prev) => [...prev, { type: 'rag_response', text: messageText }]);
                setIsProcessing(false); 
            }
        };

        ws.current.onclose = () => {
            console.log("Desconectado do servidor FastAPI RAG");
            setIsConnected(false);
            setIsProcessing(false);
            setMessages((prev) => [...prev, { type: 'system', text: 'Desconectado do sistema RAG.' }]);
        };

        ws.current.onerror = (error) => {
            console.error("Erro no WebSocket:", error);
            setMessages((prev) => [...prev, { type: 'error', text: 'Ocorreu um erro no WebSocket.' }]);
            setIsConnected(false);
            setIsProcessing(false);
        };

        return () => {
            if (ws.current && ws.current.readyState === WebSocket.OPEN) {
                ws.current.close();
            }
        };
    }, []);

    useEffect(() => {
        if (chatboxRef.current) {
            chatboxRef.current.scrollTop = chatboxRef.current.scrollHeight;
        }
    }, [messages]);

    const sendMessage = () => {
        if (input.trim() && isConnected && ws.current.readyState === WebSocket.OPEN && !isProcessing) {
            ws.current.send(input);
            setMessages((prev) => [...prev, { type: 'user', text: input }]);
            setInput('');
            setIsProcessing(true);
        } else if (!isConnected) {
            alert("Não conectado ao sistema RAG. Certifique-se de que o servidor FastAPI está rodando.");
        } else if (isProcessing) {
            alert("Por favor, aguarde a resposta atual.");
        }
    };

    return (
        <div className="chat-container">
            <h1>Multi-Agent RAG Chat</h1>
            <div className="chat-status">
                Status: <span className={isConnected ? "status-connected" : "status-disconnected"}>
                    {isConnected ? "Conectado" : "Desconectado"}
                </span>
                {isProcessing && <span className="status-processing"> (Processando...)</span>}
            </div>
            <div ref={chatboxRef} className="chat-box">
                {messages.map((msg, index) => (
                    <div key={index} className={`message ${msg.type}`}>
                        {msg.type === 'user' && <strong>Você: </strong>}
                        {msg.type === 'system' && <strong>Sistema: </strong>}
                        {msg.type === 'error' && <strong>Erro: </strong>}
                        
                        {/* Renderiza a resposta RAG dentro de <pre> */}
                        {msg.type === 'rag_response' ? (
                            <pre>{msg.text}</pre>
                        ) : (
                            // Outros tipos de mensagem (user, system, error) são renderizados como texto direto
                            // Você pode adicionar um <span> ou <div> se quiser mais controle de estilo.
                            // Para 'system' e 'error' que vêm como texto puro, isso funciona bem.
                            msg.text
                        )}
                    </div>
                ))}
            </div>
            <div className="chat-input-area">
                <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && sendMessage()}
                    placeholder={isConnected ? "Faça sua pergunta..." : "Conectando..."}
                    disabled={!isConnected || isProcessing}
                />
                <button onClick={sendMessage} disabled={!isConnected || isProcessing}>
                    {isProcessing ? "Enviando..." : "Enviar"}
                </button>
            </div>
        </div>
    );
}

export default Chat;
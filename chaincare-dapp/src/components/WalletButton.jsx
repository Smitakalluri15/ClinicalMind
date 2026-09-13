import React, { useState } from 'react';
import { useWallet } from '../hooks/useWallet';

export default function WalletButton() {
  const { account, balance, isConnected, isConnecting, connectWallet, disconnectWallet } = useWallet();
  const [isHovered, setIsHovered] = useState(false);

  const truncateAddress = (addr) => {
    if (!addr) return '';
    return `${addr.substring(0, 6)}...${addr.substring(addr.length - 4)}`;
  };

  if (isConnecting) {
    return (
      <button 
        disabled
        className="flex items-center space-x-2 px-5 py-2.5 rounded-xl bg-indigo-950/50 border border-indigo-500/30 text-indigo-300 font-medium cursor-not-allowed animate-pulse"
      >
        <svg className="animate-spin h-4 w-4 text-indigo-400" viewBox="0 0 24 24" fill="none">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
        </svg>
        <span>Connecting...</span>
      </button>
    );
  }

  if (isConnected && account) {
    return (
      <button
        onClick={disconnectWallet}
        onMouseEnter={() => setIsHovered(true)}
        onMouseLeave={() => setIsHovered(false)}
        className="flex items-center space-x-3 px-4 py-2.5 rounded-xl bg-slate-900 border border-slate-800 hover:border-rose-500/40 hover:bg-rose-950/20 text-slate-200 font-medium transition-all duration-300 shadow-lg shadow-indigo-950/20"
      >
        {isHovered ? (
          <span className="text-rose-400 text-sm flex items-center space-x-1.5">
            <svg className="h-4 w-4 text-rose-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2">
              <path strokeLinecap="round" strokeLinejoin="round" d="M17 16l4-4m0 0l-4-4m4 4H7m6 4v1a3 3 0 01-3 3H6a3 3 0 01-3-3V7a3 3 0 013-3h4a3 3 0 013 3v1" />
            </svg>
            <span>Disconnect</span>
          </span>
        ) : (
          <>
            <div className="flex items-center space-x-1.5 pr-2 border-r border-slate-800">
              <div className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
              <span className="text-sm font-semibold tracking-wide text-indigo-300">{balance || '0.0000'} ETH</span>
            </div>
            <span className="text-sm font-mono text-slate-400">{truncateAddress(account)}</span>
          </>
        )}
      </button>
    );
  }

  return (
    <button
      onClick={connectWallet}
      className="relative group overflow-hidden px-6 py-2.5 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white font-medium transition-all duration-300 shadow-md shadow-indigo-500/20 hover:shadow-indigo-500/40 active:scale-[0.98]"
    >
      <span className="relative z-10 flex items-center space-x-2">
        <svg className="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth="2.5">
          <path strokeLinecap="round" strokeLinejoin="round" d="M21 12a9 9 0 01-9 9m9-9a9 9 0 00-9-9m9 9H3m9 9a9 9 0 01-9-9m9 9c1.657 0 3-4.03 3-9s-1.343-9-3-9m0 18c-1.657 0-3-4.03-3-9s1.343-9 3-9m-9 9a9 9 0 019-9" />
        </svg>
        <span>Connect Wallet</span>
      </span>
      <div className="absolute inset-0 w-full h-full bg-gradient-to-r from-indigo-500 to-violet-500 opacity-0 group-hover:opacity-100 transition-opacity duration-300" />
    </button>
  );
}

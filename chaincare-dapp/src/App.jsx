import React from 'react';
import { Routes, Route } from 'react-router-dom';
import { WalletProvider } from './hooks/useWallet';
import Navbar from './components/Navbar';
import Home from './pages/Home';
import Donate from './pages/Donate';
import History from './pages/History';
import Leaderboard from './pages/Leaderboard';
import Badges from './pages/Badges';

export default function App() {
  return (
    <WalletProvider>
      <div className="flex flex-col min-h-screen bg-slate-950 text-slate-100">
        {/* Navigation Bar */}
        <Navbar />

        {/* Page Content */}
        <main className="flex-grow">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/donate" element={<Donate />} />
            <Route path="/history" element={<History />} />
            <Route path="/leaderboard" element={<Leaderboard />} />
            <Route path="/badges" element={<Badges />} />
          </Routes>
        </main>

        {/* Global Footer */}
        <footer className="border-t border-slate-900 bg-slate-950 py-6 text-center text-xs text-slate-600 font-medium">
          <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
            <p>© {new Date().getFullYear()} ChainCare. All rights reserved.</p>
            <p className="flex items-center space-x-1.5">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              <span>Sponsoring gasless NGO donations on Base Sepolia.</span>
            </p>
          </div>
        </footer>
      </div>
    </WalletProvider>
  );
}

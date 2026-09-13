import React from 'react';
import { useWallet } from '../hooks/useWallet';

export default function Badges() {
  const { isConnected } = useWallet();

  const achievements = [
    {
      id: 1,
      title: "Genesis Donor",
      description: "Contributed to your first campaign on ChainCare.",
      criteria: "Complete 1 donation",
      icon: "🌱",
      color: "from-emerald-600 to-teal-600",
      unlocked: isConnected, // Simulate unlock if wallet connected
    },
    {
      id: 2,
      title: "Oasis Guardian",
      description: "Supported clean water projects globally.",
      criteria: "Donate to Clean Water campaigns",
      icon: "🌊",
      color: "from-blue-600 to-cyan-600",
      unlocked: isConnected, // Mock unlocked state
    },
    {
      id: 3,
      title: "Forest Ranger",
      description: "Contributed towards carbon sequestration and tree planting.",
      criteria: "Donate 0.1 ETH total to Environment",
      icon: "🌲",
      color: "from-green-600 to-emerald-700",
      unlocked: false,
    },
    {
      id: 4,
      title: "High Roller",
      description: "Made a high-value single donation.",
      criteria: "Donate >= 0.5 ETH in one tx",
      icon: "💎",
      color: "from-indigo-600 to-violet-600",
      unlocked: false,
    },
    {
      id: 5,
      title: "Super Donor",
      description: "Consistently supported multiple humanitarian efforts.",
      criteria: "Complete 5 or more donations",
      icon: "👑",
      color: "from-amber-500 to-orange-600",
      unlocked: false,
    },
  ];

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8 bg-slate-950 text-slate-100 min-h-screen">
      <div className="max-w-3xl mb-12">
        <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl text-white">
          Donor Badges
        </h1>
        <p className="mt-3 text-lg text-slate-400">
          Unlock unique NFT badges as you contribute to NGO campaigns. Badges are minted directly to your connected wallet address on Base Sepolia.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 sm:grid-cols-2 lg:grid-cols-3">
        {achievements.map((badge) => (
          <div
            key={badge.id}
            className={`relative overflow-hidden rounded-2xl border p-6 flex flex-col justify-between transition-all duration-300 ${
              badge.unlocked
                ? 'bg-slate-900/40 border-indigo-500/20 shadow-md shadow-indigo-500/5'
                : 'bg-slate-900/10 border-slate-950/80 opacity-60'
            }`}
          >
            <div>
              {/* Badge Icon and Glow */}
              <div className="flex justify-between items-start mb-6">
                <div className={`flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-tr ${badge.color} text-3xl shadow-lg`}>
                  {badge.icon}
                </div>
                {badge.unlocked ? (
                  <span className="inline-flex items-center rounded-full bg-emerald-950/50 border border-emerald-900/30 px-2.5 py-0.5 text-xs font-semibold text-emerald-400">
                    Unlocked
                  </span>
                ) : (
                  <span className="inline-flex items-center rounded-full bg-slate-950/80 border border-slate-900 px-2.5 py-0.5 text-xs font-semibold text-slate-500">
                    Locked
                  </span>
                )}
              </div>

              <h3 className="text-lg font-bold text-white mb-1.5">{badge.title}</h3>
              <p className="text-sm text-slate-400 leading-relaxed mb-4">{badge.description}</p>
            </div>

            <div className="pt-4 border-t border-slate-900 text-xs flex justify-between text-slate-500 font-semibold">
              <span>CRITERIA</span>
              <span className="text-indigo-400/90 font-mono font-semibold">{badge.criteria}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

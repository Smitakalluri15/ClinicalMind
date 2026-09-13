import React from 'react';

export default function Leaderboard() {
  const topDonors = [
    {
      rank: 1,
      address: "0x892a...f902",
      totalDonated: "5.4500 ETH",
      level: 18,
      badges: 7,
      isUser: false,
    },
    {
      rank: 2,
      address: "0xc2b1...38a2",
      totalDonated: "4.1200 ETH",
      level: 14,
      badges: 5,
      isUser: false,
    },
    {
      rank: 3,
      address: "0xfa93...0c7e",
      totalDonated: "3.2000 ETH",
      level: 11,
      badges: 4,
      isUser: false,
    },
    {
      rank: 4,
      address: "0x77d1...1c9b",
      totalDonated: "1.8500 ETH",
      level: 8,
      badges: 3,
      isUser: false,
    },
    {
      rank: 5,
      address: "0x51c2...b7e6",
      totalDonated: "0.9500 ETH",
      level: 5,
      badges: 2,
      isUser: false,
    },
  ];

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 lg:px-8 bg-slate-950 text-slate-100 min-h-screen">
      <div className="max-w-3xl mb-12">
        <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl text-white">
          Donor Leaderboard
        </h1>
        <p className="mt-3 text-lg text-slate-400">
          Celebrate the top change-makers in our community. Sponsoring causes helps you rise in levels, climb the charts, and unlock exclusive rewards.
        </p>
      </div>

      <div className="overflow-hidden rounded-2xl border border-slate-900 bg-slate-900/20 backdrop-blur-sm">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-900 bg-slate-950 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <th className="px-6 py-4 w-20">Rank</th>
                <th className="px-6 py-4">Donor Address</th>
                <th className="px-6 py-4">Level</th>
                <th className="px-6 py-4">Badges Earned</th>
                <th className="px-6 py-4 text-right">Total Donated</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-900 text-sm">
              {topDonors.map((donor) => {
                const getRankBadge = (rank) => {
                  if (rank === 1) return <span className="flex h-6 w-6 items-center justify-center rounded-full bg-amber-500/20 text-xs font-bold text-amber-400 border border-amber-500/30">🥇</span>;
                  if (rank === 2) return <span className="flex h-6 w-6 items-center justify-center rounded-full bg-slate-300/20 text-xs font-bold text-slate-300 border border-slate-300/30">🥈</span>;
                  if (rank === 3) return <span className="flex h-6 w-6 items-center justify-center rounded-full bg-amber-800/20 text-xs font-bold text-amber-700 border border-amber-800/30">🥉</span>;
                  return <span className="flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs font-bold text-slate-500">{rank}</span>;
                };

                return (
                  <tr key={donor.rank} className="hover:bg-slate-900/30 transition-colors">
                    <td className="px-6 py-4 font-bold">{getRankBadge(donor.rank)}</td>
                    <td className="px-6 py-4 font-mono font-medium text-slate-300">{donor.address}</td>
                    <td className="px-6 py-4">
                      <span className="inline-flex items-center rounded-md bg-indigo-950/50 border border-indigo-900/30 px-2 py-0.5 text-xs font-semibold text-indigo-400">
                        Lv {donor.level}
                      </span>
                    </td>
                    <td className="px-6 py-4 text-slate-400 font-medium">✨ {donor.badges} badges</td>
                    <td className="px-6 py-4 text-right text-indigo-300 font-mono font-bold">{donor.totalDonated}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

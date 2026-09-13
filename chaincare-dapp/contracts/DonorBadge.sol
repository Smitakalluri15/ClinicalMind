// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "@openzeppelin/contracts/token/ERC721/ERC721.sol";
import "@openzeppelin/contracts/access/Ownable.sol";
import "@openzeppelin/contracts/utils/Base64.sol";
import "@openzeppelin/contracts/utils/Strings.sol";

contract DonorBadge is ERC721, Ownable {
    using Strings for uint256;

    address public donationContract;
    uint256 private _nextTokenId;

    struct BadgeDetails {
        uint256 ngoId;
        uint256 amount;
    }

    mapping(uint256 => BadgeDetails) public tokenDetails;

    event DonationContractUpdated(address indexed oldContract, address indexed newContract);
    event BadgeMinted(address indexed to, uint256 indexed tokenId, uint256 ngoId, uint256 amount);

    modifier onlyDonationContract() {
        require(msg.sender == donationContract, "Caller is not the donation contract");
        _;
    }

    constructor(address _donationContract) ERC721("ChainCare Donor Badge", "CCDB") Ownable(msg.sender) {
        donationContract = _donationContract;
        emit DonationContractUpdated(address(0), _donationContract);
    }

    function setDonationContract(address _donationContract) external onlyOwner {
        address oldContract = donationContract;
        donationContract = _donationContract;
        emit DonationContractUpdated(oldContract, _donationContract);
    }

    function mintBadge(address to, uint256 ngoId, uint256 amount) external onlyDonationContract {
        _nextTokenId++;
        uint256 tokenId = _nextTokenId;
        _safeMint(to, tokenId);
        tokenDetails[tokenId] = BadgeDetails(ngoId, amount);
        emit BadgeMinted(to, tokenId, ngoId, amount);
    }

    function getSVG(uint256 ngoId) public pure returns (string memory) {
        string memory ngoName = "";
        if (ngoId == 1) ngoName = "Food Relief";
        else if (ngoId == 2) ngoName = "Education Fund";
        else if (ngoId == 3) ngoName = "Animal Welfare";
        else if (ngoId == 4) ngoName = "Disaster Relief";
        else ngoName = "NGO Supporter";

        string memory svg = string(abi.encodePacked(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="100%" height="100%">',
            '<defs>',
            '<linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">',
            '<stop offset="0%" stop-color="#8b5cf6"/>',
            '<stop offset="100%" stop-color="#6366f1"/>',
            '</linearGradient>',
            '</defs>',
            '<rect width="400" height="400" rx="30" fill="url(#g)"/>',
            '<circle cx="200" cy="180" r="60" fill="none" stroke="white" stroke-width="4" opacity="0.3"/>',
            '<text x="200" y="195" font-family="Outfit,Inter,sans-serif" font-size="50" font-weight="bold" fill="white" text-anchor="middle">CC</text>',
            '<text x="200" y="290" font-family="Outfit,Inter,sans-serif" font-size="20" font-weight="bold" fill="white" text-anchor="middle">', ngoName, '</text>',
            '<text x="200" y="320" font-family="Outfit,Inter,sans-serif" font-size="14" fill="#c7d2fe" text-anchor="middle">Base Sepolia Testnet</text>',
            '</svg>'
        ));
        return string(abi.encodePacked("data:image/svg+xml;base64,", Base64.encode(bytes(svg))));
    }

    function tokenURI(uint256 tokenId) public view override returns (string memory) {
        _requireOwned(tokenId);
        BadgeDetails memory details = tokenDetails[tokenId];
        
        uint256 integerPart = details.amount / 1e18;
        uint256 fractionalPart = (details.amount % 1e18) / 1e14; // 4 decimals
        
        string memory fractionStr = fractionalPart.toString();
        // Pad with leading zeros if necessary
        if (fractionalPart < 10) {
            fractionStr = string(abi.encodePacked("000", fractionStr));
        } else if (fractionalPart < 100) {
            fractionStr = string(abi.encodePacked("00", fractionStr));
        } else if (fractionalPart < 1000) {
            fractionStr = string(abi.encodePacked("0", fractionStr));
        }

        string memory amountStr = string(abi.encodePacked(integerPart.toString(), ".", fractionStr, " ETH"));

        string memory json = Base64.encode(bytes(string(abi.encodePacked(
            '{"name": "ChainCare Donor Badge #', tokenId.toString(), '", ',
            '"description": "ChainCare Gasless Donation achievement badge NFT on Base Sepolia.", ',
            '"image": "', getSVG(details.ngoId), '", ',
            '"attributes": [',
                '{"trait_type": "NGO ID", "value": "', details.ngoId.toString(), '"},',
                '{"trait_type": "Donation Amount", "value": "', amountStr, '"}',
            ']}'
        ))));

        return string(abi.encodePacked("data:application/json;base64,", json));
    }
}
